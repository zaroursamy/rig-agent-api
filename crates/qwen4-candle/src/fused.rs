use anyhow::{Result, ensure};
use candle_core::{DType, Storage, Tensor as T};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::MTLSize;
use std::{
    collections::HashMap,
    sync::{LazyLock, Mutex},
};

type Pipelines = HashMap<(u64, &'static str), ComputePipeline>;

fn dispatch(
    name: &'static str,
    inputs: &[&T],
    outputs: &[&T],
    threads: usize,
    n: usize,
) -> Result<()> {
    static CACHE: LazyLock<Mutex<Pipelines>> = LazyLock::new(Default::default);
    let dev = inputs[0].device().as_metal_device()?;
    let gpu = dev.device();
    let mut cache = CACHE
        .lock()
        .map_err(|_| anyhow::anyhow!("pipeline cache poisoned"))?;
    let key = (gpu.registry_id(), name);
    if !cache.contains_key(&key) {
        let lib = gpu.new_library_with_source(include_str!("fused.metal"), None)?;
        for entry in ["delta", "norm_gate", "swiglu", "stream_norm"] {
            let f = lib.get_function(entry, None)?;
            cache.insert(
                (key.0, entry),
                gpu.new_compute_pipeline_state_with_function(&f)?,
            );
        }
    }
    let pipeline = cache[&key].clone();
    drop(cache);
    let guard = dev.command_encoder()?;
    let enc = guard.as_ref();
    enc.set_compute_pipeline_state(&pipeline);
    for (i, t) in inputs.iter().chain(outputs).enumerate() {
        ensure!(
            t.is_contiguous()
                && t.dtype() == DType::F32
                && t.device().same_device(inputs[0].device())
        );
        let (s, l) = t.storage_and_layout();
        let Storage::Metal(m) = &*s else {
            anyhow::bail!("expected Metal storage")
        };
        let offset = l.start_offset() * 4;
        ensure!(offset % 16 == 0);
        if i < inputs.len() {
            enc.set_input_buffer(i, Some(m.buffer()), offset);
        } else {
            enc.set_output_buffer(i, Some(m.buffer()), offset);
        }
    }
    if name == "delta" {
        enc.set_bytes(7, &(n as u32));
    }
    let size = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    ensure!(threads.is_multiple_of(256));
    enc.dispatch_thread_groups(size(threads / 256), size(256));
    Ok(())
}

pub fn swiglu(gate: &T, up: &T) -> Result<T> {
    ensure!(gate.dims() == up.dims());
    let out = gate.zeros_like()?;
    dispatch("swiglu", &[gate, up], &[&out], gate.elem_count(), 0)?;
    Ok(out)
}

pub fn stream_norm(x: &T, w: &T) -> Result<T> {
    let n = x.dim(0)?;
    ensure!(x.dims() == [n, 4, 2048] && w.elem_count() == 8192);
    let out = x.zeros_like()?;
    dispatch("stream_norm", &[x, w], &[&out], n * 4 * 256, 0)?;
    Ok(out)
}

pub fn delta(qkv: &T, ba: &T, bias: &T, a: &T, state: &mut Option<T>) -> Result<T> {
    let n = qkv.dim(0)?;
    ensure!(
        qkv.dims() == [n, 8192]
            && ba.dims() == [n, 64]
            && bias.elem_count() == 32
            && a.elem_count() == 32
    );
    let next = T::zeros((32, 128, 128), DType::F32, qkv.device())?;
    let prev = match state.as_ref() {
        Some(s) => s.clone(),
        None => next.zeros_like()?,
    };
    ensure!(prev.dims() == next.dims());
    let rows = T::zeros((n, 4096), DType::F32, qkv.device())?;
    dispatch(
        "delta",
        &[qkv, ba, bias, a, &prev],
        &[&next, &rows],
        4096 * 32,
        n,
    )?;
    *state = Some(next);
    Ok(rows)
}

pub fn norm_gate(rows: &T, w: &T, qkvz: &T) -> Result<T> {
    let n = rows.dim(0)?;
    ensure!(rows.dims() == [n, 4096] && w.elem_count() == 128 && qkvz.dims() == [n, 12288]);
    let out = rows.zeros_like()?;
    dispatch("norm_gate", &[rows, w, qkvz], &[&out], n * 1024, 0)?;
    Ok(out)
}

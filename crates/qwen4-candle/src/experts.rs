//! Bridge to Candle Metal's indexed Q4_K kernel (not exposed by QMatMul).
use anyhow::{Result, ensure};
use candle_core::{DType, Storage, Tensor};
use candle_metal_kernels::{metal::Buffer, source::Source};
use objc2_metal::MTLSize;
use std::sync::Arc;

pub(crate) struct Experts {
    pub gate: Arc<Buffer>,
    pub up: Arc<Buffer>,
    pub down: Arc<Buffer>,
}

impl Experts {
    pub fn forward(&self, x: &Tensor, scores: &Tensor) -> Result<Tensor> {
        let n = x.dim(0)?;
        ensure!(scores.dims() == [n, 256]);
        let ids = scores
            .arg_sort_last_dim(false)?
            .narrow(1, 0, 8)?
            .contiguous()?;
        let weights = candle_nn::ops::softmax(&scores.gather(&ids, 1)?, 1)?;
        let gate = indexed(&self.gate, x, &ids, 2048, 512)?;
        let mid = crate::fused::swiglu(&gate, &indexed(&self.up, x, &ids, 2048, 512)?)?;
        let y = indexed(&self.down, &mid, &ids, 512, 2048)?;
        Ok(y.broadcast_mul(&weights.unsqueeze(2)?)?.sum(1)?)
    }
}

// One SIMD group per four output rows, token and selected expert.
// Gate/up share one input per token. Down has one input per selected expert.
fn indexed(w: &Buffer, x: &Tensor, ids: &Tensor, k: usize, m: usize) -> Result<Tensor> {
    let n = ids.dim(0)?;
    let inputs = if k == 2048 { 1 } else { 8 };
    ensure!(x.is_contiguous() && x.dtype() == DType::F32 && x.elem_count() == n * inputs * k);
    ensure!(ids.is_contiguous() && ids.dtype() == DType::U32 && ids.dims() == [n, 8]);
    let device = x.device().as_metal_device()?;
    let pipeline = device.kernels().load_pipeline(
        device.device(),
        Source::Quantized,
        "kernel_mul_mv_id_q4_K_f32",
    )?;
    let out = Tensor::zeros((n, 8, m), DType::F32, x.device())?;
    {
        let (xs, xl) = x.storage_and_layout();
        let (indices, il) = ids.storage_and_layout();
        let (dst, _) = out.storage_and_layout();
        let (Storage::Metal(xs), Storage::Metal(indices), Storage::Metal(dst)) =
            (&*xs, &*indices, &*dst)
        else {
            anyhow::bail!("expected Metal tensors")
        };
        let guard = device.command_encoder()?;
        let enc = guard.as_ref();
        enc.set_compute_pipeline_state(&pipeline);
        enc.set_input_buffer(0, Some(w), 0);
        enc.set_input_buffer(1, Some(xs.buffer()), 4 * xl.start_offset());
        enc.set_output_buffer(2, Some(dst.buffer()), 0);
        enc.set_input_buffer(3, Some(indices.buffer()), 4 * il.start_offset());
        // GGML ABI: dimensions and byte strides for indices, Q4_K weights,
        // float activations, then output. 144 bytes per 256 weights.
        let row = k / 256 * 144;
        let params = [
            8,
            n,
            8 * 4,
            k,
            m,
            256,
            144,
            row,
            row * m,
            k,
            inputs,
            n,
            1,
            4,
            4 * k,
            4 * k * inputs,
            m,
            8,
            4 * m,
        ];
        for (i, p) in params.iter().enumerate() {
            enc.set_bytes(4 + i, &(*p as u64));
        }
        enc.set_threadgroup_memory_length(0, 16);
        enc.dispatch_thread_groups(
            MTLSize {
                width: m / 4,
                height: 1,
                depth: n * 8,
            },
            MTLSize {
                width: 4,
                height: 8,
                depth: 1,
            },
        );
    }
    Ok(out)
}

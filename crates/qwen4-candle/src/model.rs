use crate::{
    Chat, Checkpoint,
    weights::{Fields, Weight, number},
};
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Module, Tensor as T, quantized::QMatMul};
use candle_nn::kv_cache::{Cache as PoolCache, KvCache};
use candle_nn::ops::{sigmoid, softmax};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[derive(Default)]
struct Layer {
    weights: HashMap<String, Vec<QMatMul>>,
    #[cfg(feature = "metal")]
    experts: Option<crate::experts::Experts>,
}

#[derive(Clone)]
struct Cache {
    conv: Vec<T>,
    state: Option<T>,
    kv: KvCache,
    pools: PoolCache,
    tail: Vec<T>,
}

#[derive(Clone)]
struct Sequence {
    layers: [Cache; 40],
    ple: Vec<T>,
    tokens: Vec<u32>,
}

/// Continuation owned by a single agent invocation. Never shared across chats.
#[derive(Default)]
pub struct Session {
    previous: Option<(Arc<()>, Box<Sequence>)>,
}

pub struct Model {
    identity: Arc<()>,
    device: Device,
    layers: Vec<Layer>,
    head: Layer,
    embedding: Weight,
    ple: Weight,
    mult: Vec<u64>,
    offsets: Vec<u64>,
    sizes: Vec<u64>,
    chat: Chat,
    system: Mutex<Option<Box<Sequence>>>,
}

// Qwen4 ChatML starts with <|im_start|>system\n ... <|im_end|>.
// Only this prefix may be retained across requests.
fn system_prefix(ids: &[u32]) -> &[u32] {
    let mut len = 0;
    while ids[len..].starts_with(&[248045, 8678, 198])
        && let Some(end) = ids[len..].iter().position(|&id| id == 248046)
    {
        len += end + 1;
        if ids.get(len) == Some(&198) {
            len += 1;
        }
    }
    &ids[..len]
}

pub struct Generation {
    pub cached_tokens: usize,
    pub prefill: Duration,
    pub decode: Duration,
    pub text: String,
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub stopped: bool,
}

fn rms(x: &T, w: &T) -> Result<T> {
    let scale = (x.sqr()?.mean_keepdim(1)? + 1e-6)?.sqrt()?;
    Ok(x.broadcast_div(&scale)?.broadcast_mul(w)?)
}

fn conv(history: &mut Vec<T>, x: T, w: &T, dilation: usize) -> Result<T> {
    if history.len() == 3 * dilation + 1 {
        history.remove(0);
    }
    history.push(x.reshape((8192, 1))?);
    let mut out = T::zeros((8192, 1), DType::F32, w.device())?;
    for (i, t) in history.iter().rev().step_by(dilation).enumerate() {
        out = (out + (t * w.narrow(1, 3 - i, 1)?)?)?;
    }
    Ok(out.silu()?)
}

// Four causal taps. Retain the last three input rows across chunk boundaries.
fn conv_batch(history: &mut Vec<T>, x: T, w: &T) -> Result<T> {
    let n = x.dim(0)?;
    if n == 1 {
        return Ok(conv(history, x, w, 1)?.reshape((1, 8192))?);
    }
    let mut parts = Vec::new();
    if history.len() < 3 {
        parts.push(T::zeros((3 - history.len(), 8192), DType::F32, x.device())?);
    }
    for t in history.iter().skip(history.len().saturating_sub(3)) {
        parts.push(t.reshape((1, 8192))?);
    }
    parts.push(x);
    let all = T::cat(&parts, 0)?;
    history.clear();
    for i in n..n + 3 {
        history.push(all.get(i)?.reshape((8192, 1))?);
    }
    let mut y = T::zeros((n, 8192), DType::F32, w.device())?;
    for i in (0..4).rev() {
        y = (y + all
            .narrow(0, i, n)?
            .broadcast_mul(&w.narrow(1, i, 1)?.t()?)?)?;
    }
    Ok(y.silu()?)
}

fn top(scores: &[f32], n: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..scores.len()).collect();
    ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    ids.truncate(n);
    ids
}

fn rope(x: T, pos: usize) -> Result<T> {
    rotary(x, pos, 1)
}

fn rotary(x: T, pos: usize, n: usize) -> Result<T> {
    let (rows, width) = x.dims2()?;
    let x = x.reshape((n, rows / n, width))?;
    let mut sin = Vec::with_capacity(n * 32);
    let mut cos = Vec::with_capacity(n * 32);
    for p in pos..pos + n {
        for i in 0..32 {
            let (s, c) = (p as f32 / 1e7f32.powf(i as f32 / 32.)).sin_cos();
            sin.push(s);
            cos.push(c);
        }
    }
    let s = T::from_vec(sin, (n, 1, 32), x.device())?;
    let c = T::from_vec(cos, (n, 1, 32), x.device())?;
    let a = x.narrow(2, 0, 32)?;
    let b = x.narrow(2, 32, 32)?;
    Ok(T::cat(
        &[
            (a.broadcast_mul(&c)? - b.broadcast_mul(&s)?)?,
            (b.broadcast_mul(&c)? + a.broadcast_mul(&s)?)?,
            x.narrow(2, 64, width - 64)?,
        ],
        2,
    )?
    .reshape((rows, width))?)
}

impl Default for Cache {
    fn default() -> Self {
        // Allocate on first use and grow by blocks for long contexts.
        Self {
            kv: KvCache::new(1, 512),
            pools: PoolCache::new(0, 128),
            conv: vec![],
            state: None,
            tail: vec![],
        }
    }
}

impl Sequence {
    fn fork(&self) -> Result<Box<Self>> {
        // Candle appends in place. Only immutable recurrent tensors can share
        // storage with another request, including when two turns interleave.
        let mut copy = Box::new(self.clone());
        for (src, dst) in self.layers.iter().zip(&mut copy.layers) {
            if let (Some(k), Some(v)) = (src.kv.k()?, src.kv.v()?) {
                dst.kv = KvCache::new(1, src.kv.k_cache().max_seq_len());
                dst.kv.append(&k.contiguous()?, &v.contiguous()?)?;
            }
            if let Some(pools) = src.pools.current_data()? {
                dst.pools = PoolCache::new(0, src.pools.max_seq_len());
                dst.pools.append(&pools)?;
            }
        }
        Ok(copy)
    }
}

impl Layer {
    fn w(&self, name: &str) -> &T {
        match &self.weights[name][0] {
            QMatMul::Tensor(t) => t,
            _ => unreachable!(),
        }
    }
    fn mm(&self, name: &str, x: &T) -> Result<T> {
        self.weights[name][0]
            .forward(x)
            .with_context(|| format!("project {name}"))
    }
    fn norm(&self, name: &str, x: &T) -> Result<T> {
        rms(x, &self.w(name).reshape(x.dims())?)
    }
    fn mix(&self, name: &str, x: &T) -> Result<(T, Option<T>)> {
        let n = x.dim(0)?;
        let w = self.w(&format!("{name}_norm")).reshape((4, 2048))?;
        let normalize = || -> Result<T> {
            #[cfg(feature = "metal")]
            if x.device().is_metal() {
                return crate::fused::stream_norm(x, &w);
            }
            let scale = (x.sqr()?.mean_keepdim(2)? + 1e-6)?.sqrt()?;
            Ok(x.broadcast_div(&scale)?.broadcast_mul(&w)?)
        };
        let xn = normalize()?.reshape((n, 8192))?;
        let head = name == "output_hc";
        let down = if head { "down" } else { "down_inject" };
        let lo = (self.mm(&format!("{name}_{down}"), &xn)? * 0.25)?;
        let gate = self.mm(&format!("{name}_up"), &lo.narrow(1, 0, 256)?.silu()?)?;
        let mixed = (xn * sigmoid(&gate)?)?.reshape((n, 4, 2048))?.mean(1)?;
        let inject = if head {
            None
        } else {
            Some((sigmoid(&lo.narrow(1, 256, 4)?)? * 2.)?.reshape((n, 4, 1))?)
        };
        Ok((mixed, inject))
    }
    fn ple(&self, x: &T, emb: &T, history: &mut Vec<T>) -> Result<T> {
        let key = self.norm(
            "ple_norm_key",
            &self.mm("ple_key", emb)?.reshape((4, 2048))?,
        )?;
        let query = self.norm("ple_norm_query", x)?;
        let score = ((key * query)?.sum_keepdim(1)? / 2048f64.sqrt())?;
        let gate = sigmoid(&(score.sign()? * score.abs()?.maximum(1e-6f32)?.sqrt()?)?)?;
        let gated = gate.broadcast_mul(&self.mm("ple_value", emb)?)?;
        let z = self.norm("ple_norm_conv", &gated)?;
        let y = conv(history, z, self.w("ple_conv1d"), 3)?.reshape((4, 2048))?;
        Ok((x + (gated + y)?)?)
    }
    fn delta(&self, x: &T, c: &mut Cache) -> Result<T> {
        let n = x.dim(0)?;
        let qkvz = self.mm("attn_qkv_gate", x)?;
        let ba = self.mm("ssm_beta_alpha", x)?;
        let qkv = conv_batch(
            &mut c.conv,
            qkvz.narrow(1, 0, 8192)?.contiguous()?,
            self.w("ssm_conv1d"),
        )?;
        #[cfg(feature = "metal")]
        if x.device().is_metal() {
            let rows = crate::fused::delta(
                &qkv,
                &ba,
                self.w("ssm_dt.bias"),
                self.w("ssm_a"),
                &mut c.state,
            )?;
            let gated = crate::fused::norm_gate(&rows, self.w("ssm_norm"), &qkvz)?;
            return self.mm("ssm_out", &gated);
        }
        let beta = sigmoid(&ba.narrow(1, 0, 32)?)?.reshape((n, 32, 1))?;
        let a = ba.narrow(1, 32, 32)?.broadcast_add(self.w("ssm_dt.bias"))?;
        let sp = (a.relu()? + (a.abs()?.neg()?.exp()? + 1.)?.log()?)?;
        let decay = sp
            .broadcast_mul(self.w("ssm_a"))?
            .exp()?
            .reshape((n, 32, 1, 1))?;
        // GGUF V heads were permuted into tiled order during conversion.
        let heads = |start| -> Result<T> {
            let t = qkv.narrow(1, start, 2048)?.reshape((n, 16, 128))?;
            let norm = (t.sqr()?.sum_keepdim(2)? + 1e-6)?.sqrt()?;
            Ok(t.broadcast_div(&norm)?.repeat((1, 2, 1))?.unsqueeze(3)?)
        };
        let q = (heads(0)? / 128f64.sqrt())?;
        let k = heads(2048)?;
        let v = qkv.narrow(1, 4096, 4096)?.reshape((n, 32, 128))?;
        let read = |s: &T, h: &T| s.broadcast_mul(h)?.sum(1);
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let state = match &c.state {
                Some(s) => s.broadcast_mul(&decay.get(i)?)?,
                None => T::zeros((32, 128, 128), DType::F32, x.device())?,
            };
            let key = k.get(i)?;
            let diff = (v.get(i)? - read(&state, &key)?)?.broadcast_mul(&beta.get(i)?)?;
            let next = (state + key.broadcast_mul(&diff.unsqueeze(1)?)?)?;
            rows.push(read(&next, &q.get(i)?)?);
            c.state = Some(next);
        }
        let norm = rms(&T::cat(&rows, 0)?, self.w("ssm_norm"))?.reshape((n, 4096))?;
        self.mm("ssm_out", &(norm * sigmoid(&qkvz.narrow(1, 8192, 4096)?)?)?)
    }
    fn select(&self, x: &T, c: &mut Cache, pos: usize) -> Result<Option<T>> {
        let projected = self.mm("indexer.k_proj", x)?;
        for i in 0..x.dim(0)? {
            c.tail.push(projected.narrow(0, i, 1)?);
            if c.tail.len() == 4 {
                let pool = T::cat(&c.tail, 0)?.mean_keepdim(0)?;
                let k = rope(rms(&pool, self.w("indexer.k_norm"))?, pos + i - 3)?;
                c.pools.append(&k)?;
                c.tail.clear();
            }
        }
        // All complete groups and the causal tail fit until group 513.
        if (pos + 1) / 4 <= 512 {
            return Ok(None);
        }
        let q = rope(
            rms(
                &self.mm("indexer.q_proj", x)?.reshape((4, 128))?,
                self.w("indexer.q_norm"),
            )?,
            pos,
        )?;
        let scores = q
            .matmul(&c.pools.current_data()?.unwrap().t()?)?
            .relu()?
            .sum(0)?
            .to_vec1::<f32>()?;
        let rows = selected_rows(&scores, pos);
        Ok(Some(T::new(rows.as_slice(), x.device())?))
    }
    fn attention(&self, x: &T, c: &mut Cache, pos: usize) -> Result<T> {
        let n = x.dim(0)?;
        // Once sparse routing is active, each query has its own selected rows.
        if n > 1 && (pos + n) / 4 > 512 {
            let mut rows = Vec::with_capacity(n);
            for j in 0..n {
                rows.push(self.attention(&x.narrow(0, j, 1)?, c, pos + j)?);
            }
            return Ok(T::cat(&rows, 0)?);
        }
        let selection = self.select(x, c, pos)?;
        let qg = self.mm("attn_q", x)?.reshape((n * 16, 512))?;
        let q = rotary(rms(&qg.narrow(1, 0, 256)?, self.w("attn_q_norm"))?, pos, n)?
            .reshape((n, 2, 8, 256))?
            .transpose(0, 1)?
            .reshape((2, n * 8, 256))?;
        let k = rotary(
            rms(
                &self.mm("attn_k", x)?.reshape((n * 2, 256))?,
                self.w("attn_k_norm"),
            )?,
            pos,
            n,
        )?;
        let heads = |t: T| t.reshape((n, 2, 256))?.transpose(0, 1)?.contiguous();
        let (keys, values) = c.kv.append(&heads(k)?, &heads(self.mm("attn_v", x)?)?)?;
        let (keys, values) = match selection {
            Some(ids) => (
                keys.contiguous()?.index_select(&ids, 1)?,
                values.contiguous()?.index_select(&ids, 1)?,
            ),
            None => (keys, values),
        };
        let scores = (q.matmul(&keys.transpose(1, 2)?)? / 16.)?;
        let scores = if n == 1 {
            scores
        } else {
            let mut mask = vec![0f32; n * (pos + n)];
            for (i, row) in mask.chunks_exact_mut(pos + n).enumerate() {
                row[pos + i + 1..].fill(f32::NEG_INFINITY);
            }
            let mask = T::from_vec(mask, (n, 1, pos + n), x.device())?;
            scores
                .reshape((2, n, 8, pos + n))?
                .broadcast_add(&mask)?
                .reshape((2, n * 8, pos + n))?
        };
        let out = softmax(&scores, 2)?
            .matmul(&values)?
            .reshape((2, n, 8, 256))?
            .transpose(0, 1)?
            .reshape((n * 16, 256))?;
        let gated = (out * sigmoid(&qg.narrow(1, 256, 256)?.contiguous()?)?)?;
        self.mm("attn_output", &gated.reshape((n, 4096))?)
    }
    fn moe(&self, x: &T) -> Result<T> {
        let scores = self.mm("ffn_gate_inp", x)?;
        let expert = |suffix: &str, i: usize| -> Result<T> {
            let mat =
                |name: &str, t: &T| self.weights[&format!("ffn_{name}_{suffix}")][i].forward(t);
            let gate = mat("gate", x)?;
            let up = mat("up", x)?;
            #[cfg(feature = "metal")]
            if x.device().is_metal() {
                return Ok(mat("down", &crate::fused::swiglu(&gate, &up)?)?);
            }
            let mid = (gate.silu()? * up)?;
            Ok(mat("down", &mid)?)
        };
        let gate = sigmoid(
            &x.broadcast_mul(&self.w("ffn_gate_inp_shexp").reshape((1, 2048))?)?
                .sum_keepdim(1)?,
        )?;
        let mut y = expert("shexp", 0)?.broadcast_mul(&gate)?;
        #[cfg(feature = "metal")]
        if let Some(experts) = &self.experts {
            return Ok((y + experts.forward(x, &scores)?)?);
        }
        let scores = scores.flatten_all()?.to_vec1::<f32>()?;
        let ids = top(&scores, 8);
        let weights: Vec<_> = ids
            .iter()
            .map(|&i| (scores[i] - scores[ids[0]]).exp())
            .collect();
        let sum = weights.iter().sum::<f32>();
        for (i, w) in ids.into_iter().zip(weights) {
            y = (y + (expert("exps", i)? * (w / sum) as f64)?)?;
        }
        Ok(y)
    }
}

#[cfg(feature = "metal")]
fn load_experts(
    cp: &mut Checkpoint,
    i: usize,
    d: &candle_core::MetalDevice,
) -> Result<crate::experts::Experts> {
    let mut load = |name| -> Result<_> {
        let w = cp
            .tensors
            .remove(&format!("blk.{i}.ffn_{name}_exps.weight"))
            .context("missing expert matrix")?;
        Ok(d.new_buffer_with_data(&w.part(0, 1)?)?)
    };
    Ok(crate::experts::Experts {
        gate: load("gate")?,
        up: load("up")?,
        down: load("down")?,
    })
}

impl Model {
    pub fn load(mut cp: Checkpoint, device: Device) -> Result<Self> {
        let chat = cp.chat()?;
        let field = |key: &str| {
            cp.metadata
                .field(&format!("qwen4exp.ple.{key}"))?
                .to_vec()?
                .iter()
                .map(number)
                .collect::<Result<Vec<_>>>()
        };
        let mult = field("layer_multipliers")?;
        let offsets = field("head_offsets")?;
        let sizes = field("head_vocab_sizes")?;
        let embedding = cp.tensors.remove("token_embd.weight").unwrap();
        let ple = cp.tensors.remove("per_layer_token_embd.weight").unwrap();
        let mut layers: Vec<_> = (0..40).map(|_| Layer::default()).collect();
        #[cfg(feature = "metal")]
        if let Device::Metal(d) = &device {
            for (i, layer) in layers.iter_mut().enumerate() {
                if cp
                    .tensors
                    .contains_key(&format!("blk.{i}.ffn_gate_exps.weight"))
                {
                    layer.experts = Some(load_experts(&mut cp, i, d)?);
                }
            }
        }
        let mut head = Layer::default();
        for (name, w) in cp.tensors {
            let key = name.strip_suffix(".weight").unwrap_or(&name);
            let (layer, key) = if let Some(s) = key.strip_prefix("blk.") {
                let (i, k) = s.split_once('.').unwrap();
                (&mut layers[i.parse::<usize>()?], k)
            } else {
                (&mut head, key)
            };
            layer.weights.insert(
                key.to_owned(),
                w.load(&device).with_context(|| format!("loading {name}"))?,
            );
        }
        Ok(Self {
            device,
            layers,
            head,
            embedding,
            ple,
            mult,
            offsets,
            sizes,
            chat,
            identity: Arc::new(()),
            system: Mutex::default(),
        })
    }
    fn ngrams(&self, tokens: &[u32]) -> Result<T> {
        let mut ids = tokens.iter().rev().copied();
        let mut hash = ids.next().unwrap() as u64 * self.mult[0];
        let mut cut = false;
        let mut rows = Vec::with_capacity(2048);
        for n in 1..=2 {
            let id = ids.next().unwrap_or(248044);
            cut |= id == 248044;
            hash ^= (if cut { 248044 } else { id } as u64) * self.mult[n];
            for i in (n - 1) * 8..n * 8 {
                rows.extend(
                    self.ple
                        .row((self.offsets[i] + hash % self.sizes[i]) as usize)?,
                );
            }
        }
        Ok(T::from_vec(rows, (1, 2048), &self.device)?)
    }
    fn forward(&self, s: &mut Sequence, ids: &[u32]) -> Result<T> {
        let pos = s.tokens.len();
        let n = ids.len();
        let mut rows = Vec::with_capacity(n * 2048);
        for &id in ids {
            rows.extend(self.embedding.row(id as usize)?);
        }
        let mut x = T::from_vec(rows, (n, 1, 2048), &self.device)?.repeat((1, 4, 1))?;
        s.tokens.extend_from_slice(ids);
        for (i, (l, c)) in self.layers.iter().zip(&mut s.layers).enumerate() {
            if i == 1 {
                let mut rows = Vec::with_capacity(n);
                for j in 0..n {
                    let emb = self.ngrams(&s.tokens[..=pos + j])?;
                    rows.push(l.ple(&x.get(j)?, &emb, &mut s.ple).context("PLE")?);
                }
                x = T::stack(&rows, 0)?;
            }
            let (z, w) = l.mix("hc_attn", &x)?;
            let y = if i % 4 == 3 {
                l.attention(&z, c, pos).context("QSA")?
            } else {
                l.delta(&z, c).context("GDN")?
            };
            x = (x + w.unwrap().broadcast_mul(&y.unsqueeze(1)?)?)?;
            let (z, w) = l.mix("hc_ffn", &x)?;
            x = (x + w.unwrap().broadcast_mul(&l.moe(&z)?.unsqueeze(1)?)?)?;
        }
        Ok(x)
    }

    fn prefill(&self, s: &mut Sequence, ids: &[u32]) -> Result<()> {
        let batch = if self.device.is_metal() { 32 } else { 1 };
        for chunk in ids.chunks(batch) {
            self.forward(s, chunk)?;
        }
        Ok(())
    }

    fn step(&self, s: &mut Sequence, id: u32) -> Result<T> {
        let x = self.forward(s, &[id])?;
        let (y, _) = self.head.mix("output_hc", &x)?;
        Ok(self.head.mm("output", &y)?.flatten_all()?)
    }
    pub fn logits(&self, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut s = Sequence::default();
        ids.iter()
            .map(|&id| Ok(self.step(&mut s, id)?.to_vec1()?))
            .collect()
    }
    /// Populate only complete ChatML system messages, including tool definitions.
    pub fn warm_system(&self, request: serde_json::Value, context: usize) -> Result<usize> {
        let ids = self.chat.encode(&self.chat.render(request)?)?;
        let prefix = system_prefix(&ids);
        ensure!(
            !prefix.is_empty() && prefix.len() < context,
            "invalid system prefix length {} for context {context}",
            prefix.len()
        );
        let mut state = Box::default();
        self.prefill(&mut state, prefix)?;
        self.device.synchronize()?;
        *self
            .system
            .lock()
            .map_err(|_| anyhow::anyhow!("system cache poisoned"))? = Some(state);
        Ok(prefix.len())
    }

    pub fn generate(
        &self,
        request: serde_json::Value,
        context: usize,
        limit: usize,
    ) -> Result<Generation> {
        self.generate_in(&mut Session::default(), request, context, limit)
    }

    pub fn generate_in(
        &self,
        session: &mut Session,
        request: serde_json::Value,
        context: usize,
        limit: usize,
    ) -> Result<Generation> {
        let ids = self.chat.encode(&self.chat.render(request)?)?;
        ensure!(
            !ids.is_empty() && ids.len() < context && limit > 0,
            "prompt {} tokens, context {context}, output limit {limit}",
            ids.len()
        );
        let start = Instant::now();
        let prompt = &ids[..ids.len() - 1];
        let mut s = match session.previous.take() {
            Some((owner, state))
                if Arc::ptr_eq(&owner, &self.identity) && prompt.starts_with(&state.tokens) =>
            {
                state
            }
            _ => Box::default(),
        };
        let prefix = system_prefix(prompt);
        let mut cached_tokens = s.tokens.len();
        if cached_tokens == 0 && !prefix.is_empty() {
            let mut cache = self
                .system
                .lock()
                .map_err(|_| anyhow::anyhow!("system cache poisoned"))?;
            if let Some(saved) = cache.as_ref().filter(|v| v.tokens == prefix) {
                s = saved.fork()?;
                cached_tokens = prefix.len();
            } else {
                self.prefill(&mut s, prefix)?;
                *cache = Some(s.fork()?);
            }
        }
        let remaining = &prompt[s.tokens.len()..];
        self.prefill(&mut s, remaining)?;
        // Metal queues work asynchronously. Attribute queued prompt work to prefill.
        self.device.synchronize()?;
        let prefill = start.elapsed();
        let decode_start = Instant::now();
        let mut id = *ids.last().unwrap();
        let mut out = vec![];
        let mut stopped = false;
        for _ in 0..limit.min(context - ids.len()) {
            id = self.step(&mut s, id)?.argmax(0)?.to_scalar::<u32>()?;
            if matches!(id, 248044 | 248046 | 248063..=248065) {
                stopped = true;
                break;
            }
            out.push(id);
        }
        // The sampled stop token has not been consumed by step yet.
        session.previous = Some((self.identity.clone(), s));
        Ok(Generation {
            cached_tokens,
            prefill,
            decode: decode_start.elapsed(),
            text: self.chat.decode(&out)?,
            input_tokens: ids.len(),
            output_tokens: out.len() + usize::from(stopped),
            stopped,
        })
    }
}
impl Default for Sequence {
    fn default() -> Self {
        Self {
            layers: std::array::from_fn(|_| Cache::default()),
            ple: vec![],
            tokens: vec![],
        }
    }
}
impl Model {
    #[cfg(feature = "metal")]
    pub fn metal_bytes(&self) -> Result<usize> {
        Ok(self
            .device
            .as_metal_device()?
            .device()
            .current_allocated_size())
    }
    pub fn metal(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let cp = Checkpoint::open(path)?;
        Self::load(cp, Device::new_metal(0)?)
    }
}

fn selected_rows(scores: &[f32], pos: usize) -> Vec<u32> {
    let mut ids = top(scores, 512);
    ids.sort_unstable();
    ids.into_iter()
        .flat_map(|i| 4 * i..4 * i + 4)
        .chain((pos + 1) / 4 * 4..pos + 1)
        .map(|i| i as u32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chunked_convolution_preserves_history() -> Result<()> {
        let d = &Device::Cpu;
        let w = T::new(&[[0.25f32, 0.5, -0.5, 1.]], d)?.repeat((8192, 1))?;
        let mut single = vec![];
        let mut batch = vec![];
        let mut pos = 0;
        for n in [2, 1, 5, 1, 2] {
            let input = T::arange(pos as u32, (pos + n) as u32, d)?
                .to_dtype(DType::F32)?
                .reshape((n, 1))?
                .repeat((1, 8192))?;
            let actual = conv_batch(&mut batch, input.clone(), &w)?;
            for i in 0..n {
                let expected = conv(&mut single, input.get(i)?, &w, 1)?;
                assert_eq!(
                    expected.flatten_all()?.to_vec1::<f32>()?,
                    actual.get(i)?.to_vec1::<f32>()?
                );
            }
            pos += n;
        }
        Ok(())
    }
    #[test]
    fn forks_keep_distinct_kv_storage() -> Result<()> {
        let mut s = Sequence::default();
        let ones = T::ones((2, 1, 1), DType::F32, &Device::Cpu)?;
        s.layers[3].kv.append(&ones, &ones)?;
        let mut fork = s.fork()?;
        s.layers[3].kv.append(&ones, &ones)?;
        fork.layers[3]
            .kv
            .append(&ones.zeros_like()?, &ones.zeros_like()?)?;
        assert_eq!(
            s.layers[3]
                .kv
                .k()?
                .unwrap()
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![1.; 4]
        );
        Ok(())
    }
    #[test]
    fn cache_stops_before_user_content() {
        let ids = include_str!("../tests/fixtures/tool.ref")
            .lines()
            .map(|s| s.parse::<u32>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(system_prefix(&ids), &ids[..133]);
        assert!(system_prefix(&ids[..131]).is_empty());
        assert!(system_prefix(&ids[133..]).is_empty());
    }
    #[test]
    fn sparse_selection_keeps_tail_and_drops_lowest_pool() {
        let scores: Vec<_> = (0..513).map(|x| x as f32).collect();
        assert_eq!(selected_rows(&scores, 2054), (4..=2054).collect::<Vec<_>>());
    }
    #[test]
    fn partial_rotary_preserves_suffix() -> Result<()> {
        let x = T::ones((2, 256), DType::F32, &Device::Cpu)?;
        let y = rope(x, 1)?.to_vec2::<f32>()?;
        assert!((y[0][0] - (1f32.cos() - 1f32.sin())).abs() < 1e-6);
        assert_eq!(&y[1][64..], &[1.; 192]);
        Ok(())
    }
    #[test]
    fn dilated_ple_reads_three_steps_back() -> Result<()> {
        let d = &Device::Cpu;
        let mut h = vec![];
        let w = T::new(&[[0f32, 0., 1., 0.]], d)?.repeat((8192, 1))?;
        for i in 0..11 {
            let x = T::full(i as f32, (8192, 1), d)?;
            let y = conv(&mut h, x, &w, 3)?.to_vec2::<f32>()?[0][0];
            let z = (i - 3).max(0) as f32;
            assert!((y - z / (1. + (-z).exp())).abs() < 1e-5);
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "metal"))]
#[test]
#[ignore = "requires local GGUF and Metal"]
fn sparse_attention_with_full_cache() -> Result<()> {
    let cp = Checkpoint::open(std::env::var("QWEN4_MODEL_PATH")?)?;
    let d = Device::new_metal(0)?;
    // Metal must honor the stride between heads of a partially filled cache.
    let mut kv = KvCache::new(1, 512);
    let data = T::arange(0u32, 2 * 7 * 256, &d)?
        .to_dtype(DType::F32)?
        .reshape((2, 7, 256))?;
    let (keys, values) = kv.append(&data, &data)?;
    let q = T::ones((2, 8, 256), DType::F32, &d)?;
    let attend = |k: &T, v: &T| -> Result<_> {
        Ok(q.matmul(&k.transpose(1, 2)?)?
            .matmul(v)?
            .flatten_all()?
            .to_vec1::<f32>()?)
    };
    assert_eq!(attend(&keys, &values)?, attend(&data, &data)?);
    let mut layer = Layer::default();
    for (name, w) in cp.tensors {
        if let Some(k) = name.strip_prefix("blk.3.")
            && (k.starts_with("attn_") || k.starts_with("indexer."))
        {
            layer
                .weights
                .insert(k.trim_end_matches(".weight").to_string(), w.load(&d)?);
        }
    }
    // Begin with 513 complete groups, then append one unpooled token.
    let mut cache = Cache::default();
    cache.kv.append(
        &T::zeros((2, 2052, 256), DType::F32, &d)?,
        &T::ones((2, 2052, 256), DType::F32, &d)?,
    )?;
    cache.pools.append(&T::zeros((513, 128), DType::F32, &d)?)?;
    let x = T::ones((1, 2048), DType::F32, &d)?;
    let y = layer.attention(&x, &mut cache, 2052)?;
    assert_eq!(y.dims(), [1, 2048]);
    let v = y.flatten_all()?.to_vec1::<f32>()?;
    assert!(v.iter().all(|n| n.is_finite()) && v.iter().any(|n| *n != 0.));
    Ok(())
}

#[cfg(all(test, feature = "metal"))]
#[test]
#[ignore = "requires local GGUF and Metal"]
fn system_cache_with_four_layers() -> Result<()> {
    // One complete GDN/GDN/GDN/QSA group keeps the test small.
    let mut cp = Checkpoint::open(std::env::var("QWEN4_MODEL_PATH")?)?;
    cp.tensors.retain(|name, _| {
        !name.starts_with("blk.") || (0..4).any(|i| name.starts_with(&format!("blk.{i}.")))
    });
    let mut model = Model::load(cp, Device::new_metal(0)?)?;
    model.layers.truncate(4);
    let ids = include_str!("../tests/fixtures/tool.ref")
        .lines()
        .take(67)
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    let compare = |batch: usize| -> Result<_> {
        let mut state = Sequence::default();
        model.device.synchronize()?;
        let start = Instant::now();
        for chunk in ids.chunks(batch) {
            model.forward(&mut state, chunk)?;
        }
        model.device.synchronize()?;
        println!(
            "four layers, {} tokens, batch {batch}: {:?}",
            ids.len(),
            start.elapsed()
        );
        model.step(&mut state, 198)
    };
    let single = compare(1)?;
    let batched = compare(32)?;
    let diff = (&single - &batched)?;
    let rms = diff.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
    let max = diff.abs()?.max_all()?.to_scalar::<f32>()?;
    println!("prefill logit RMS {rms}, max {max}");
    assert!(rms < 0.002 && max < 0.01);
    assert_eq!(
        single.argmax(0)?.to_scalar::<u32>()?,
        batched.argmax(0)?.to_scalar::<u32>()?
    );
    let run = |system: &str, user: &str| {
        model.generate(
            serde_json::json!({"messages":[
                {"role":"system","content":system},
                {"role":"user","content":user}
            ]}),
            128,
            3,
        )
    };
    let mut session = Session::default();
    let req = serde_json::json!({"messages":[{"role":"user","content":"Bonjour"}]});
    let first = model.generate_in(&mut session, req.clone(), 128, 1)?;
    let follow = serde_json::json!({"messages":[{"role":"user","content":"Bonjour"},
        {"role":"assistant","content":""},{"role":"user","content":"Encore"}]});
    let next = model.generate_in(&mut session, follow.clone(), 128, 2)?;
    assert_eq!(next.cached_tokens, first.input_tokens);
    assert_eq!(next.text, model.generate(follow, 128, 2)?.text);
    assert!(model.generate_in(&mut session, req, 128, 1)?.cached_tokens < first.input_tokens);
    let prefix = model.warm_system(
        serde_json::json!({"messages":[
            {"role":"system","content":"En anglais"},
            {"role":"user","content":"Placeholder"}
        ]}),
        128,
    )?;
    let startup = run("En anglais", "Salut")?;
    assert_eq!(startup.cached_tokens, prefix);
    assert!(prefix > 0 && prefix < startup.input_tokens);
    let cold = run("En français", "Bonjour")?;
    assert_eq!(cold.cached_tokens, 0);
    let warm = run("En français", "Salut")?;
    assert!(warm.cached_tokens > 0);
    assert_eq!(run("En anglais", "Salut")?.cached_tokens, 0);
    let fresh = run("En français", "Salut")?;
    assert_eq!(fresh.cached_tokens, 0);
    assert_eq!(fresh.text, warm.text);
    assert_eq!(fresh.output_tokens, warm.output_tokens);
    Ok(())
}

#[cfg(all(test, feature = "metal"))]
#[test]
#[ignore = "requires local GGUF and Metal"]
fn indexed_moe_matches_individual_experts() -> Result<()> {
    let mut cp = Checkpoint::open(std::env::var("QWEN4_MODEL_PATH")?)?;
    let d = Device::new_metal(0)?;
    let mut layer = Layer::default();
    for (name, w) in &cp.tensors {
        if let Some(k) = name.strip_prefix("blk.0.ffn_") {
            layer.weights.insert(
                format!("ffn_{}", k.trim_end_matches(".weight")),
                w.load(&d)?,
            );
        }
    }
    let x = T::arange(0u32, 3 * 2048, &d)?
        .to_dtype(DType::F32)?
        .sin()?
        .reshape((3, 2048))?;
    let expected = T::cat(
        &(0..3)
            .map(|i| layer.moe(&x.narrow(0, i, 1)?))
            .collect::<Result<Vec<_>>>()?,
        0,
    )?;
    layer.experts = Some(load_experts(&mut cp, 0, d.as_metal_device()?)?);
    let actual = layer.moe(&x)?;
    let error = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(error < 0.001, "max MoE error {error}");
    Ok(())
}

#[cfg(all(test, feature = "metal"))]
#[test]
#[ignore = "fixed-token Metal benchmark, requires QWEN4_MODEL_PATH"]
fn replay_benchmark() -> Result<()> {
    let model = Model::metal(std::env::var("QWEN4_MODEL_PATH")?)?;
    let ids = include_str!("../tests/fixtures/tool.ref")
        .lines()
        .take(160)
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    for run in 0..=3 {
        let mut state = Sequence::default();
        model.device.synchronize()?;
        let start = Instant::now();
        model.prefill(&mut state, &ids[..127])?;
        model.step(&mut state, ids[127])?;
        model.device.synchronize()?;
        let prefill = start.elapsed();
        let start = Instant::now();
        for &id in &ids[128..] {
            model.step(&mut state, id)?;
            model.device.synchronize()?;
        }
        let decode = start.elapsed();
        if run > 0 {
            println!(
                "REPLAY {:.6} {:.6}",
                prefill.as_secs_f64(),
                decode.as_secs_f64()
            );
        }
    }
    Ok(())
}

use anyhow::{Context, Result, bail, ensure};
use candle_core::{
    Device, Tensor,
    quantized::{
        GgmlDType, QMatMul, QStorage, QTensor,
        gguf_file::{Content, Value},
    },
};
use serde_json::{Value as Json, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::{Cursor, Read},
    os::unix::fs::FileExt,
    path::Path,
    sync::Arc,
};

pub(crate) type Metadata = HashMap<String, Value>;
pub(crate) trait Fields {
    fn field(&self, name: &str) -> Result<&Value>;
}
impl Fields for Metadata {
    fn field(&self, name: &str) -> Result<&Value> {
        self.get(name)
            .with_context(|| format!("missing GGUF field {name}"))
    }
}
pub(crate) fn number(v: &Value) -> Result<u64> {
    Ok(match v {
        Value::I32(x) => u64::try_from(*x)?,
        Value::I64(x) => u64::try_from(*x)?,
        _ => v.to_u64()?,
    })
}
fn matches(v: &Value, target: &Json) -> bool {
    match v {
        Value::Array(a) => target
            .as_array()
            .is_some_and(|b| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| matches(x, y))),
        Value::String(s) => target == s,
        Value::Bool(b) => target == b,
        Value::F32(f) => target.as_f64().map(|x| x as f32) == Some(*f),
        _ => number(v).is_ok_and(|n| target == n),
    }
}
pub struct Checkpoint {
    pub(crate) metadata: Metadata,
    pub(crate) tensors: BTreeMap<String, Weight>,
}
pub(crate) struct Weight {
    file: Arc<File>,
    offset: u64,
    kind: u32,
    dims: Vec<usize>,
    bytes: usize,
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

impl Checkpoint {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let prefix = path
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_suffix("00001-of-00003.gguf"))
            .context("expected first shard ...00001-of-00003.gguf")?;
        let schema: Json = serde_json::from_str(include_str!("../schema.json"))?;
        let mut expected = HashMap::new();
        let mut group = |prefix: &str, key: &str| {
            for (name, shape) in schema[key].as_object().unwrap() {
                expected.insert(format!("{prefix}{name}"), shape);
            }
        };
        group("", "global");
        for i in 0..40 {
            let p = format!("blk.{i}.");
            group(&p, "common");
            group(&p, if i % 4 == 3 { "qsa" } else { "gdn" });
            if i == 1 {
                group(&p, "ple");
            }
        }
        let mut cp = Self {
            metadata: HashMap::new(),
            tensors: BTreeMap::new(),
        };
        for i in 0..3 {
            let p = path.with_file_name(format!("{prefix}{:05}-of-00003.gguf", i + 1));
            let file = Arc::new(
                File::open(&p).with_context(|| format!("cannot open shard {}", p.display()))?,
            );
            let len = file.metadata()?.len();
            // Candle understands the metadata but not IQ4_NL. Give its reader only
            // the metadata section and consume the tensor directory separately.
            let mut buf = Vec::new();
            (&*file)
                .take(if i == 0 { 16 << 20 } else { 1 << 20 })
                .read_to_end(&mut buf)?;
            ensure!(
                buf.len() >= 24 && &buf[..8] == b"GGUF\x03\0\0\0",
                "invalid GGUF v3 header {}",
                p.display()
            );
            let count = u64::from_le_bytes(buf[8..16].try_into()?);
            ensure!(
                count == [0, 118, 764][i],
                "unexpected tensor count {count} in {}",
                p.display()
            );
            buf[8..16].fill(0);
            let mut r = Cursor::new(buf);
            let meta = Content::read(&mut r)?.metadata;
            for (key, n) in [
                ("split.no", i),
                ("split.count", 3),
                ("split.tensors.count", 882),
            ] {
                ensure!(
                    number(meta.field(key)?)? == n as u64,
                    "bad {key} in {}",
                    p.display()
                );
            }
            if let Some(alignment) = meta.get("general.alignment") {
                ensure!(
                    number(alignment)? == 32,
                    "unsupported alignment in {}",
                    p.display()
                );
            }
            if i == 0 {
                for (k, v) in schema["metadata"].as_object().unwrap() {
                    ensure!(
                        matches(meta.field(k)?, v),
                        "incompatible {k}: {:?}",
                        meta.field(k)?
                    );
                }
                cp.metadata = meta;
            }
            let mut entries = vec![];
            for _ in 0..count {
                let n = read_u64(&mut r)?;
                ensure!(n <= 128, "invalid tensor name");
                let mut bytes = vec![0; n as usize];
                r.read_exact(&mut bytes)?;
                let name = String::from_utf8(bytes)?;
                let rank = read_u32(&mut r)?;
                ensure!((1..=3).contains(&rank), "bad rank {name}");
                let mut dims = (0..rank)
                    .map(|_| Ok(read_u64(&mut r)? as usize))
                    .collect::<Result<Vec<_>>>()?;
                dims.reverse();
                let kind = read_u32(&mut r)?;
                let offset = read_u64(&mut r)?;
                let shape = expected
                    .remove(&name)
                    .with_context(|| format!("duplicate or unexpected tensor {name}"))?;
                ensure!(
                    shape == &json!([vec![kind as usize], dims.clone()].concat()),
                    "incompatible {name}: {kind} {dims:?}, expected {shape}"
                );
                let elems = dims.iter().product::<usize>();
                let bytes = match kind {
                    0 => elems * 4,
                    30 => elems * 2,
                    8 => elems / 32 * 34,
                    12 => elems / 256 * 144,
                    20 => elems / 32 * 18,
                    _ => bail!("unsupported GGML type {kind}"),
                };
                entries.push((
                    offset,
                    name,
                    Weight {
                        file: file.clone(),
                        offset,
                        kind,
                        dims,
                        bytes,
                    },
                ));
            }
            let base = r.position().next_multiple_of(32);
            entries.sort_by_key(|e| e.0);
            let mut end = base;
            for (offset, name, mut w) in entries {
                ensure!(
                    offset % 32 == 0
                        && offset <= len
                        && base + offset >= end
                        && base + offset + w.bytes as u64 <= len,
                    "invalid offset or truncated {name}"
                );
                w.offset += base;
                end = w.offset + w.bytes as u64;
                cp.tensors.insert(name, w);
            }
        }
        ensure!(expected.is_empty(), "missing tensors {:?}", expected.keys());
        Ok(cp)
    }
    pub fn inventory(&self) -> BTreeMap<&'static str, (usize, usize)> {
        let mut map = BTreeMap::new();
        for w in self.tensors.values() {
            let entry = map
                .entry(match w.kind {
                    0 => "F32",
                    8 => "Q8_0",
                    12 => "Q4_K",
                    20 => "IQ4_NL",
                    30 => "BF16",
                    _ => unreachable!(),
                })
                .or_insert((0, 0));
            entry.0 += 1;
            entry.1 += w.bytes;
        }
        map
    }
}

impl Weight {
    pub(crate) fn part(&self, i: usize, count: usize) -> Result<Vec<u8>> {
        ensure!(i < count, "row {i} out of range");
        let size = self.bytes / count;
        let mut data = vec![0; size];
        self.file
            .read_exact_at(&mut data, self.offset + (i * size) as u64)?;
        Ok(data)
    }
    pub fn row(&self, i: usize) -> Result<Vec<f32>> {
        let data = self.part(i, self.dims[0])?;
        let mut out = Vec::with_capacity(self.dims[1]);
        for block in data.chunks_exact(if self.kind == 20 { 18 } else { 34 }) {
            let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            if self.kind == 20 {
                const IQ: [i8; 16] = [
                    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                ];
                for shift in [0, 4] {
                    out.extend(
                        block[2..]
                            .iter()
                            .map(|x| scale * IQ[((x >> shift) & 15) as usize] as f32),
                    );
                }
            } else {
                out.extend(block[2..].iter().map(|x| scale * (*x as i8) as f32));
            }
        }
        Ok(out)
    }
    pub fn dense(&self, d: &Device) -> Result<Tensor> {
        let data = self.part(0, 1)?;
        let v: Vec<f32> = if self.kind == 30 {
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|x| half::bf16::from_le_bytes([x[0], x[1]]).to_f32())
                .collect()
        } else {
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes(*x))
                .collect()
        };
        Ok(Tensor::from_vec(v, self.dims.as_slice(), d)?)
    }
    pub fn load(&self, d: &Device) -> Result<Vec<QMatMul>> {
        if self.kind == 0 || self.kind == 30 {
            return Ok(vec![QMatMul::Tensor(self.dense(d)?)]);
        }
        // Separate expert matrices for CPU and the Metal parity reference.
        // Production Metal loads packed experts directly in Model::load.
        let count = if self.dims.len() == 3 {
            self.dims[0]
        } else {
            1
        };
        let shape = &self.dims[self.dims.len() - 2..];
        (0..count)
            .map(|i| {
                let bytes = self.part(i, count)?;
                let storage = QStorage::from_data(
                    (&bytes[..]).into(),
                    d,
                    if self.kind == 12 {
                        GgmlDType::Q4K
                    } else {
                        GgmlDType::Q8_0
                    },
                )?;
                Ok(QMatMul::from_qtensor(QTensor::new(storage, shape)?)?)
            })
            .collect()
    }
}

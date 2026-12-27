use anyhow::{Result, ensure};
use qwen4_candle::Model;
fn main() -> Result<()> {
    let path = std::env::args().nth(1).unwrap();
    let bytes = std::fs::read(std::env::args().nth(2).unwrap())?;
    let ids = [9707, 11, 1879, 0];
    ensure!(
        bytes.len() == ids.len() * 248320 * 4,
        "expected four f32 logit vectors"
    );
    println!("{path} Metal: {ids:?}");
    let model = Model::metal(path)?;
    #[cfg(feature = "metal")]
    println!("allocated after load: {} bytes", model.metal_bytes()?);
    let mut pass = true;
    for (pos, (x, r)) in model
        .logits(&ids)?
        .iter()
        .zip(bytes.as_chunks::<{ 248320 * 4 }>().0.iter())
        .enumerate()
    {
        let y: Vec<_> = r
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| f32::from_le_bytes(*p))
            .collect();
        let argmax = |a: &[f32]| {
            a.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        let errors = x.iter().zip(&y).map(|(a, b)| (a - b).abs());
        let max = errors.clone().fold(0., f32::max);
        let rms = (errors.map(|e| e * e).sum::<f32>() / x.len() as f32).sqrt();
        println!(
            "pos {pos}: max={max} rms={rms} top1={} ref={}",
            argmax(x),
            argmax(&y)
        );
        pass &= rms < 0.002 && max < 0.01 && argmax(x) == argmax(&y);
    }
    ensure!(pass, "logits outside tolerance");
    Ok(())
}

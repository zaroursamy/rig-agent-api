#[cfg(feature = "metal")]
#[test]
#[ignore = "requires local Qwen4 GGUF and Metal"]
fn greedy_resets_state() -> anyhow::Result<()> {
    let model = qwen4_candle::Model::metal(std::env::var("QWEN4_MODEL_PATH")?)?;
    let request = serde_json::json!({"messages":[{"role":"user","content":"Bonjour !"}]});
    let a = model.generate(request.clone(), 64, 8)?;
    let b = model.generate(request, 64, 8)?;
    println!(
        "{} + {} tokens, {} bytes on Metal, {:?}",
        a.input_tokens,
        a.output_tokens,
        model.metal_bytes()?,
        a.text
    );
    assert_eq!(a.input_tokens, 25);
    assert_eq!(a.cached_tokens, 0);
    assert!(b.cached_tokens > 0 && b.cached_tokens < b.input_tokens);
    assert!(!a.text.trim().is_empty());
    assert_eq!(a.text, b.text);
    assert_eq!(a.output_tokens, b.output_tokens);
    Ok(())
}

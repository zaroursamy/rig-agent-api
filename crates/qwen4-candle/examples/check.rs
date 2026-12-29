use serde_json::json;
fn main() -> anyhow::Result<()> {
    let cp = qwen4_candle::Checkpoint::open(std::env::args().nth(1).unwrap())?;
    eprintln!("{:?}", cp.inventory());
    let chat = cp.chat()?;
    let tool = std::env::args().len() > 2;
    let req = if tool {
        json!({"tools":[{"type":"function","function":{"name":"add","parameters":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}}}}}],"messages":[{"role":"user","content":"17 + 25 ?"},{"role":"assistant","content":"","tool_calls":[{"id":"c","function":{"name":"add","arguments":"{\"a\":17,\"b\":25}"}}]},{"role":"tool","tool_call_id":"c","content":"42"}]})
    } else {
        json!({"messages":[{"role":"user","content":"Bonjour !"}]})
    };
    let s = chat.render(req)?;
    let ids = chat.encode(&s)?;
    let fixture = if tool {
        include_str!("../tests/fixtures/tool.ref")
    } else {
        include_str!("../tests/fixtures/simple.ref")
    };
    let expected = fixture
        .lines()
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    anyhow::ensure!(ids == expected, "tokenizer mismatch: {ids:?}");
    anyhow::ensure!(chat.decode(&ids)? == s, "decode mismatch");
    eprintln!("{} ids OK", ids.len());
    print!("{s}");
    Ok(())
}

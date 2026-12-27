use crate::{
    Checkpoint,
    weights::{Fields, number},
};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use tokenizers::{
    AddedToken, SplitDelimiterBehavior, Tokenizer,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

pub struct Chat {
    tokenizer: Tokenizer,
    template: String,
}

fn err(e: tokenizers::Error) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

impl Checkpoint {
    pub fn chat(&self) -> Result<Chat> {
        let m = &self.metadata;
        let tokens = m.field("tokenizer.ggml.tokens")?.to_vec()?;
        let types = m.field("tokenizer.ggml.token_type")?.to_vec()?;
        ensure!(
            tokens.len() == 248320 && types.len() == tokens.len(),
            "invalid vocabulary length"
        );
        let mut special = vec![];
        let mut vocab = Vocab::default();
        for (i, (token, ty)) in tokens.iter().zip(types).enumerate() {
            let s = token.to_string()?.clone();
            if matches!(number(ty)?, 3 | 4) {
                special.push(AddedToken::from(s.clone(), true));
            }
            vocab.insert(s, i as u32);
        }
        for (s, id) in [
            ("<|im_start|>", 248045),
            ("<|im_end|>", 248046),
            ("<|endoftext|>", 248044),
        ] {
            ensure!(vocab.get(s) == Some(&id), "invalid {s}");
        }
        let merges = m
            .field("tokenizer.ggml.merges")?
            .to_vec()?
            .iter()
            .map(|v| {
                let (a, b) = v.to_string()?.split_once(' ').context("bad merge")?;
                Ok((a.to_owned(), b.to_owned()))
            })
            .collect::<Result<Vec<_>>>()?;
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .ignore_merges(true)
            .build()
            .map_err(err)?;
        let mut tokenizer = Tokenizer::new(bpe);
        let pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let split = Split::new(
            SplitPattern::Regex(pattern.into()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(err)?;
        let byte = ByteLevel::new(false, false, false);
        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), byte.into()])));
        tokenizer.with_decoder(Some(byte));
        tokenizer.add_special_tokens(special).map_err(err)?;
        let template = m
            .field("tokenizer.chat_template")?
            .to_string()?
            .replace("{%- generation -%}", "")
            .replace("{%- endgeneration -%}", "");
        Ok(Chat {
            tokenizer,
            template,
        })
    }
}
impl Chat {
    pub fn render(&self, mut req: Value) -> Result<String> {
        for msg in req["messages"].as_array_mut().context("missing messages")? {
            if let Some(calls) = msg["tool_calls"].as_array_mut() {
                for call in calls {
                    let args = &mut call["function"]["arguments"];
                    if let Some(s) = args.as_str() {
                        *args = serde_json::from_str(s)?;
                    }
                }
            }
        }
        req["add_generation_prompt"] = true.into();
        req["enable_thinking"] = false.into();
        let mut env = minijinja::Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
        Ok(env.render_str(&self.template, req)?)
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(text, false)
            .map_err(err)?
            .get_ids()
            .to_vec())
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids, false).map_err(err)
    }
}

use anyhow::{Context, Result, ensure};
use qwen4_candle::{Generation, Model, Session};
use rig::http_client::{
    self, Bytes, Error, HttpClientExt, LazyBody, Method, MultipartForm, Request, Response,
    StatusCode, StreamingResponse,
};
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::config::Config;

tokio::task_local! {
    pub(crate) static WARMUP: ();
    pub(crate) static CHAT_SESSION: std::cell::RefCell<Session>;
}

struct Engine {
    model: Model,
    context: usize,
    limit: usize,
}

fn take<'a>(input: &mut &'a str, prefix: &str, end: &str) -> Result<&'a str> {
    let s = input
        .trim_start()
        .strip_prefix(prefix)
        .context("invalid Qwen4 tool tag")?;
    let (value, rest) = s.split_once(end).context("unfinished Qwen4 tool call")?;
    *input = rest;
    Ok(value.trim())
}

fn completion(g: Generation, turn: usize) -> Result<Value> {
    let (text, mut rest) = g
        .text
        .split_at(g.text.find("<tool_call>").unwrap_or(g.text.len()));
    let mut calls = Vec::new();
    while !rest.trim().is_empty() {
        let mut block = take(&mut rest, "<tool_call>", "</tool_call>")?;
        let name = take(&mut block, "<function=", ">")?;
        ensure!(!name.is_empty(), "missing function name");
        let mut args = json!({});
        while block.trim_start().starts_with("<parameter=") {
            let key = take(&mut block, "<parameter=", ">")?;
            let value = take(&mut block, "", "</parameter>")?;
            ensure!(args.get(key).is_none(), "duplicate parameter {key}");
            args[key] = serde_json::from_str(value).unwrap_or_else(|_| Value::from(value));
        }
        ensure!(
            block.trim() == "</function>",
            "invalid function closing tag"
        );
        calls.push(json!({"type":"function","id":format!("call_{turn}_{}",calls.len()),"function":{"name":name,"arguments":args.to_string()}}));
    }
    let mut message = json!({"role":"assistant","content":text.trim()});
    let reason = if !calls.is_empty() {
        message["tool_calls"] = calls.into();
        "tool_calls"
    } else if g.stopped {
        "stop"
    } else {
        "length"
    };
    Ok(
        json!({"id":format!("chatcmpl-{turn}"),"object":"chat.completion","created":0,"model":"Qwen4-35B-A3B",
        "choices":[{"index":0,"message":message,"finish_reason":reason}],
        "usage":{"prompt_tokens":g.input_tokens,"completion_tokens":g.output_tokens,"total_tokens":g.input_tokens+g.output_tokens}}),
    )
}

impl Engine {
    fn complete(
        &self,
        body: &[u8],
        session: &mut Session,
        wait: std::time::Duration,
        warmup: bool,
    ) -> Result<(StatusCode, Bytes)> {
        let req: Value = serde_json::from_slice(body)?;
        let messages = req["messages"].as_array().context("missing messages")?;
        let turn = messages.len();
        if warmup {
            let start = std::time::Instant::now();
            let tokens = self.model.warm_system(req, self.context)?;
            tracing::info!(
                cached_tokens = tokens,
                prefill_ms = start.elapsed().as_millis() as u64,
                "system cache ready"
            );
            // End Rig's startup turn without sampling or invoking a tool.
            let reply = json!({"id":"warmup","object":"chat.completion","created":0,"model":"Qwen4-35B-A3B",
                "choices":[{"index":0,"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":tokens,"completion_tokens":0,"total_tokens":tokens}});
            return Ok((StatusCode::OK, serde_json::to_vec(&reply)?.into()));
        }
        if let Some(result) = messages.last().filter(|m| m["role"] == "tool") {
            tracing::debug!(content=%result["content"], "tool result passed to model");
        }
        let g = self
            .model
            .generate_in(session, req, self.context, self.limit)?;
        tracing::info!(
            wait_ms = wait.as_millis() as u64,
            prompt_tokens = g.input_tokens,
            cached_tokens = g.cached_tokens,
            prefill_ms = g.prefill.as_millis() as u64,
            output_tokens = g.output_tokens,
            decode_ms = g.decode.as_millis() as u64,
            "local inference"
        );
        let reply = completion(g, turn)?;
        Ok((StatusCode::OK, serde_json::to_vec(&reply)?.into()))
    }
}

pub struct LocalInference(Arc<Mutex<Engine>>);
impl LocalInference {
    pub fn load(config: &Config) -> Result<Self> {
        let engine = Engine {
            model: Model::metal(&config.model_path)?,
            context: config.context_size,
            limit: config.max_tokens,
        };
        Ok(Self(Arc::new(Mutex::new(engine))))
    }
}

impl HttpClientExt for LocalInference {
    fn send(
        &self,
        request: Request<Bytes>,
    ) -> impl Future<Output = http_client::Result<Response<LazyBody>>> + Send + 'static {
        let engine = Arc::clone(&self.0);
        async move {
            if request.method() != Method::POST || request.uri().path() != "/v1/chat/completions" {
                return Err(Error::permanent("route d'inférence locale inconnue"));
            }

            let body = request.into_body();
            let warmup = WARMUP.try_with(|_| ()).is_ok();
            let queued = std::time::Instant::now();
            let engine = engine.lock_owned().await;
            let mut session = CHAT_SESSION
                .try_with(|cell| cell.take())
                .unwrap_or_default();
            let (reply, session) = tokio::task::spawn_blocking(move || {
                let reply = engine.complete(&body, &mut session, queued.elapsed(), warmup);
                (reply, session)
            })
            .await
            .map_err(Error::permanent)?;
            let (status, body) = reply.map_err(|error| Error::Permanent(error.into()))?;
            let _ = CHAT_SESSION.try_with(|cell| cell.replace(session));
            let body: LazyBody = Box::pin(async move { Ok(body) });

            Ok(Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .body(body)?)
        }
    }

    fn send_multipart(
        &self,
        _request: Request<MultipartForm>,
    ) -> impl Future<Output = http_client::Result<Response<LazyBody>>> + Send + 'static {
        std::future::ready(Err(Error::permanent(
            "l'inférence locale accepte les requêtes de chat JSON",
        )))
    }

    async fn send_streaming(
        &self,
        _request: Request<Bytes>,
    ) -> http_client::Result<StreamingResponse> {
        Err(Error::permanent(
            "le streaming n'est pas activé pour l'inférence locale",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reply(text: &str) -> Result<Value> {
        completion(
            Generation {
                text: text.into(),
                cached_tokens: 0,
                prefill: Default::default(),
                decode: Default::default(),
                input_tokens: 7,
                output_tokens: 5,
                stopped: true,
            },
            2,
        )
    }
    #[test]
    fn tool_call_and_usage() -> Result<()> {
        let doc = reply(
            "<tool_call>\n<function=add>\n<parameter=a>\n17\n</parameter>\n<parameter=b>\n25\n</parameter>\n</function>\n</tool_call>",
        )?;
        let choice = &doc["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        let f = &choice["message"]["tool_calls"][0]["function"];
        assert_eq!(f["name"], "add");
        assert_eq!(
            serde_json::from_str::<Value>(f["arguments"].as_str().unwrap())?,
            json!({"a":17,"b":25})
        );
        assert_eq!(doc["usage"]["total_tokens"], 12);
        assert_eq!(reply("42")?["choices"][0]["finish_reason"], "stop");
        assert!(reply("<tool_call><function=add>").is_err());
        Ok(())
    }
}

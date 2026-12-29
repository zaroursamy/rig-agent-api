use crate::config::{Backend, Config};
use rig::http_client::{
    self, Bytes, Error, HttpClientExt, LazyBody, Method, MultipartForm, Request, Response,
    StreamingResponse,
};
use std::sync::Arc;
use tokio::sync::Mutex;

#[cfg(feature = "candle")]
mod candle;
#[cfg(feature = "llamacpp")]
mod llamacpp;

#[cfg(feature = "candle")]
pub(crate) use candle::WARMUP;

pub async fn with_session<F: Future>(request: F) -> F::Output {
    #[cfg(feature = "candle")]
    let request = candle::CHAT_SESSION.scope(Default::default(), request);
    request.await
}

#[derive(Clone)]
enum Engine {
    #[cfg(feature = "candle")]
    Candle(Arc<Mutex<candle::Engine>>),
    #[cfg(feature = "llamacpp")]
    LlamaCpp(Arc<Mutex<llamacpp::Engine>>),
}

pub struct LocalInference(Engine);
impl LocalInference {
    pub fn load(config: &Config) -> anyhow::Result<Self> {
        let path = &config.model_path;
        let engine = match config.backend {
            #[cfg(feature = "candle")]
            Backend::Candle {
                context,
                max_tokens,
            } => Engine::Candle(Arc::new(Mutex::new(candle::Engine::load(
                path, context, max_tokens,
            )?))),
            #[cfg(feature = "llamacpp")]
            Backend::LlamaCpp {
                context,
                gpu_layers,
            } => Engine::LlamaCpp(Arc::new(Mutex::new(llamacpp::Engine::load(
                path, context, gpu_layers,
            )?))),
        };
        Ok(Self(engine))
    }
}

impl HttpClientExt for LocalInference {
    fn send(
        &self,
        request: Request<Bytes>,
    ) -> impl Future<Output = http_client::Result<Response<LazyBody>>> + Send + 'static {
        let engine = self.0.clone();
        async move {
            if request.method() != Method::POST || request.uri().path() != "/v1/chat/completions" {
                return Err(Error::permanent("route d'inférence locale inconnue"));
            }

            let body = request.into_body();

            let (status, body) = match engine {
                #[cfg(feature = "candle")]
                Engine::Candle(engine) => candle::send(engine, body).await?,
                #[cfg(feature = "llamacpp")]
                Engine::LlamaCpp(engine) => {
                    let mut engine = engine.lock_owned().await;
                    tokio::task::spawn_blocking(move || engine.complete(&body))
                        .await
                        .map_err(Error::permanent)?
                        .map_err(|error| Error::Permanent(error.into()))?
                }
            };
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

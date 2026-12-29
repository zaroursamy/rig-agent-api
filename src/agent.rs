use rig::providers::openai::{OpenAIConfig, wire};
use rig::{Agent, AgentBuilder};

use crate::config::Config;
use crate::error::AppError;
use crate::inference::LocalInference;
use crate::tools::adder::Adder;

/// Construit l'agent Rig avec le moteur d'inférence embarqué.
pub fn build(config: &Config) -> Result<Agent, AppError> {
    let inference =
        LocalInference::load(config).map_err(|error| AppError::Config(format!("{error:#}")))?;
    let format = match config.backend {
        #[cfg(feature = "candle")]
        crate::config::Backend::Candle { .. } => &wire::OPENAI,
        #[cfg(feature = "llamacpp")]
        crate::config::Backend::LlamaCpp { .. } => &wire::LLAMACPP,
    };
    let mut provider = OpenAIConfig::with_key(format, "");
    provider.base_url = "http://inference.invalid/v1".into();
    let model = provider.connect(inference).chat("local");

    Ok(AgentBuilder::new(model)
        .name("assistant")
        .preamble(config.preamble.clone())
        .tool(Adder)
        .default_max_turns(config.max_turns)
        .build())
}

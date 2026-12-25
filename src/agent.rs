use rig::providers::ollama::Ollama;
use rig::{Agent, AgentBuilder};

use crate::config::Config;
use crate::error::AppError;
use crate::tools::adder::Adder;

/// Construit l'agent rig à partir de la configuration.
///
/// `Ollama::from_env()` lit `OLLAMA_API_BASE_URL` (défaut : le démon local)
/// et `OLLAMA_API_KEY` (facultatif). Pour un autre provider (OpenAI,
/// Anthropic, …), remplacer le client et le modèle ci-dessous — le reste du
/// projet (tools, API HTTP) ne change pas.
pub fn build(config: &Config) -> Result<Agent, AppError> {
    let ollama =
        Ollama::from_env().map_err(|error| AppError::Config(format!("OLLAMA_API_BASE_URL : {error}")))?;

    let model = ollama.completion(&config.model);

    let agent = AgentBuilder::new(model)
        .name("assistant")
        .preamble(config.preamble.clone())
        .tool(Adder)
        .default_max_turns(config.max_turns)
        .build();

    Ok(agent)
}

use rig::providers::llamacpp;
use rig::{Agent, AgentBuilder};

use crate::config::Config;
use crate::error::AppError;
use crate::tools::adder::Adder;

/// Construit l'agent rig à partir de la configuration.
///
/// Le provider llama.cpp parle l'API OpenAI-compatible de `llama-server` :
/// `llamacpp::from_env()` lit `LLAMACPP_API_BASE_URL` (défaut :
/// `http://localhost:8080/v1`) et `LLAMACPP_API_KEY` (facultatif, serveur
/// sécurisé). Le modèle est identifié par son alias tel que le serveur le
/// liste (`GET /v1/models`) — voir `LLAMACPP_MODEL` dans la config.
pub fn build(config: &Config) -> Result<Agent, AppError> {
    let client = llamacpp::from_env()
        .map_err(|error| AppError::Config(format!("LLAMACPP_API_BASE_URL : {error}")))?;

    let model = client.chat(&config.model);

    let agent = AgentBuilder::new(model)
        .name("assistant")
        .preamble(config.preamble.clone())
        .tool(Adder)
        .default_max_turns(config.max_turns)
        .build();

    Ok(agent)
}

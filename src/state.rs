use rig::Agent;

/// État partagé du serveur axum, cloné pour chaque requête.
#[derive(Clone)]
pub struct AppState {
    /// L'agent rig, construit une seule fois au démarrage.
    pub agent: Agent,
}

impl AppState {
    pub fn new(agent: Agent) -> Self {
        Self { agent }
    }
}

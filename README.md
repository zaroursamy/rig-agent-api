# rig-agent-api

API HTTP (axum) devant un agent agentique (rig 0.47 + llama.cpp).

## Structure

```
src/
├── main.rs        # démarrage : dotenv, tracing, serveur axum + arrêt gracieux
├── config.rs      # configuration lue depuis l'environnement (.env)
├── error.rs       # AppError → réponses HTTP (thiserror + IntoResponse)
├── state.rs       # AppState partagé (l'agent rig, construit au boot)
├── agent.rs       # construction de l'agent (client llama.cpp + tools)
├── tools/
│   └── adder.rs   # outil d'exemple : gabarit pour vos prochains tools
└── api/
    ├── mod.rs     # table de routes
    ├── chat.rs    # POST /chat
    └── health.rs  # GET /health
```

## Démarrage

```sh
cp .env.example .env   # puis ajuster LLAMACPP_MODEL / LLAMACPP_API_BASE_URL
cargo run
```

L'API écoute sur `BIND_ADDRESS` (défaut `127.0.0.1:3000`).

> Le backend est `llama-server` (API OpenAI-compatible de llama.cpp). Lancez-le
> avec le modèle voulu, par exemple :
> ```sh
> llama serve --hf-repo ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M --port 8080
> ```
> puis pointez `LLAMACPP_API_BASE_URL` sur ce port et `LLAMACPP_MODEL` sur
> l'alias que le serveur liste (`GET /v1/models`).

## Endpoints

### `GET /health`

Sonde de vie : `200 ok`.

### `POST /chat`

```sh
curl -s http://127.0.0.1:3000/chat \
  -H 'content-type: application/json' \
  -d '{"message": "Combien font 17 + 25 ?"}'
```

```json
{
  "response": "17 + 25 font 42.",
  "usage": { "input_tokens": 123, "output_tokens": 45, "total_tokens": 168 }
}
```

L'agent boucle automatiquement : il appelle les outils enregistrés (`add`,
ici) jusqu'à produire sa réponse finale, dans la limite de `AGENT_MAX_TURNS`.

## Ajouter un outil

1. Créer un module dans `src/tools/` implémentant le trait `rig::tool::Tool`
   (voir `adder.rs` : `NAME`, `Args`, `Output`, `Error`, `description()`,
   `parameters()`, `call()`).
2. L'enregistrer dans `src/agent.rs` via `AgentBuilder::tool(..)`.

## Changer de provider

Tout est concentré dans `src/agent.rs` : remplacer `llamacpp::from_env()` par
le client du provider voulu (OpenAI, Anthropic, Ollama, …) et le modèle
correspondant. Le reste du projet (tools, API, erreurs) est indépendant du
provider.

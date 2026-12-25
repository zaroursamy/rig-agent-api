# Makefile — rig-agent-api
#
#   make run      → lance l'API HTTP (alias de `make api`)
#   make backend  → lance llama.cpp (llama serve) sur un port fixe
#   make help     → affiche cette aide (défaut)

SHELL := /bin/sh

# --- Backend llama.cpp (utilisé par `make backend`) ------------------------
LLAMA_BIN    ?= llama
LLAMA_HOST   ?= 127.0.0.1
LLAMA_PORT   ?= 8080
LLAMA_HF_REPO ?= ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M
LLAMA_ALIAS  ?= $(LLAMA_HF_REPO)

.DEFAULT_GOAL := help
.PHONY: help run api backend env build release test lint fmt fmt-check clean

help:
	@echo "rig-agent-api — cibles disponibles :"
	@echo ""
	@echo "  make run         Lance l'API HTTP (alias de 'make api')"
	@echo "  make api         Vérifie .env puis cargo run (serveur axum)"
	@echo "  make backend     Lance llama.cpp sur http://$(LLAMA_HOST):$(LLAMA_PORT)/v1"
	@echo "  make env         Crée .env depuis .env.example si absent"
	@echo "  make build       Compile (debug)"
	@echo "  make release     Compile (release)"
	@echo "  make test        Lance les tests"
	@echo "  make lint        cargo clippy (toutes cibles)"
	@echo "  make fmt         Formate le code (cargo fmt)"
	@echo "  make fmt-check   Vérifie le formatage sans modifier"
	@echo "  make clean       Supprime target/"
	@echo ""
	@echo "Modèle backend : $(LLAMA_HF_REPO) (port $(LLAMA_PORT))."
	@echo "Après 'make backend', aligne LLAMACPP_API_BASE_URL dans .env sur http://$(LLAMA_HOST):$(LLAMA_PORT)/v1"

env:
	@if [ ! -f .env ]; then cp .env.example .env && echo "✓ .env créé depuis .env.example"; else echo "✓ .env existe déjà"; fi

run: api

api: env
	cargo run

backend:
	@echo "→ llama serve $(LLAMA_HF_REPO) sur http://$(LLAMA_HOST):$(LLAMA_PORT)/v1 (Ctrl+C pour arrêter)"
	@echo "  N'oublie pas d'aligner LLAMACPP_API_BASE_URL dans .env sur cette URL."
	$(LLAMA_BIN) serve --host $(LLAMA_HOST) --port $(LLAMA_PORT) --hf-repo $(LLAMA_HF_REPO) --alias $(LLAMA_ALIAS)

build:
	cargo build

release:
	cargo build --release

test:
	cargo test

lint:
	cargo clippy --all-targets

fmt:
	cargo fmt

fmt-check:
	cargo fmt -- --check

clean:
	cargo clean

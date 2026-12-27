# Makefile — rig-agent-api
#
#   make run      → lance l'API HTTP (alias de `make api`)
#   make call     → envoie une requête de test à l'API HTTP
#   make help     → affiche cette aide (défaut)

SHELL := /bin/sh

API_URL ?= http://127.0.0.1:3000

.DEFAULT_GOAL := help
.PHONY: help run api call env build release test lint fmt fmt-check clean

help:
	@echo "rig-agent-api — cibles disponibles :"
	@echo ""
	@echo "  make run         Lance l'API HTTP (alias de 'make api')"
	@echo "  make api         Lance l’API et charge le GGUF sur Metal"
	@echo "  make call        Envoie un message de test à $(API_URL)/chat"
	@echo "  make env         Crée .env depuis .env.example si absent"
	@echo "  make build       Compile (debug)"
	@echo "  make release     Compile (release)"
	@echo "  make test        Lance les tests"
	@echo "  make lint        cargo clippy (toutes cibles)"
	@echo "  make fmt         Formate le code (cargo fmt)"
	@echo "  make fmt-check   Vérifie le formatage sans modifier"
	@echo "  make clean       Supprime target/"
	@echo ""

env:
	@if [ ! -f .env ]; then cp .env.example .env && echo "✓ .env créé depuis .env.example"; else echo "✓ .env existe déjà"; fi

run: api

api: env
	cargo run --release -p rig-agent-api

call:
	@curl --fail-with-body --silent --show-error \
		-H 'Content-Type: application/json' \
		-d '{"message": "Combien font 17 + 25 ?"}' \
		"$(API_URL)/chat"

build:
	cargo build

release:
	cargo build --release

test:
	cargo test --workspace

lint:
	cargo clippy --workspace --all-targets

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check

clean:
	cargo clean

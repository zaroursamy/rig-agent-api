# Makefile — rig-agent-api
#
#   make run      → lance l'API HTTP (alias de `make api`)
#   make call     → envoie une requête de test à l'API HTTP
#   make help     → affiche cette aide (défaut)

SHELL := /bin/sh

API_URL ?= http://127.0.0.1:3000

.DEFAULT_GOAL := help
.PHONY: help run api call env build release test lint fmt fmt-check clean bench-candle-llama

help:
	@echo "rig-agent-api — cibles disponibles :"
	@echo ""
	@echo "  make run         Lance l'API HTTP (ENGINE=candle ou ENGINE=llamacpp)"
	@echo "  make api         Lance l’API et charge le GGUF sur Metal"
	@echo "  make call        Envoie un message de test à $(API_URL)/chat"
	@echo "  make env         Crée .env depuis .env.example si absent"
	@echo "  make build       Compile (debug)"
	@echo "  make release     Compile (release)"
	@echo "  make test        Lance les tests"
	@echo "  make bench-candle-llama  Compare Candle et llama.cpp sur le même GGUF (Metal)"
	@echo "  make lint        cargo clippy (toutes cibles)"
	@echo "  make fmt         Formate le code (cargo fmt)"
	@echo "  make fmt-check   Vérifie le formatage sans modifier"
	@echo "  make clean       Supprime target/"
	@echo ""

env:
	@if [ ! -f .env ]; then cp .env.example .env && echo "✓ .env créé depuis .env.example"; else echo "✓ .env existe déjà"; fi

ifneq ($(strip $(ENGINE)),)
export INFERENCE_ENGINE := $(ENGINE)
endif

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

# Réutilise les sources et l’archive des anciennes compilations locales.
LLAMA_SRC ?= $(firstword $(wildcard ../llama.cpp target/*/build/rig-agent-api/*/out/llama-metal/_deps/llama_cpp-src))
LLAMA_ARCHIVE ?= target/llama-metal/librig_llama_native.a

bench-candle-llama:
	@mkdir -p target
	@set -e; \
	if [ -n "$(LLAMA_BENCH)" ]; then \
		bench="$(LLAMA_BENCH)"; \
	else \
		bench=target/qwen-bench; \
		test -f "$(LLAMA_SRC)/include/llama.h" || { echo "Définissez LLAMA_SRC vers les sources de llama.cpp." >&2; exit 1; }; \
		if [ -n "$(LLAMA_LIB)" ]; then \
			set -- -L"$(LLAMA_LIB)" -Wl,-rpath,"$(LLAMA_LIB)" -llama; \
		elif [ -f "$(LLAMA_ARCHIVE)" ]; then \
			set -- "$(LLAMA_ARCHIVE)" -lc++ -framework Metal -framework Accelerate -framework Foundation; \
		else \
			echo "Définissez LLAMA_LIB vers le dossier de libllama.dylib." >&2; exit 1; \
		fi; \
		clang -O3 -Wno-deprecated-declarations -I"$(LLAMA_SRC)/include" -I"$(LLAMA_SRC)/ggml/include" scripts/bench.c "$$@" -o "$$bench"; \
	fi; \
	echo "Benchmark Metal en cours (journal dans target/bench-candle-llama.log)"; \
	python3 scripts/bench.py "$$bench" 2>target/bench-candle-llama.log || { tail -20 target/bench-candle-llama.log >&2; exit 1; }; \
	grep 'offloaded' target/bench-candle-llama.log || echo "Vérifiez l’utilisation du GPU dans le journal."

lint:
	cargo clippy --workspace --all-targets

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check

clean:
	cargo clean

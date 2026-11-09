# Common tasks. Everything runs offline; nothing here needs an API key.
.DEFAULT_GOAL := help
unexport PYTHONPATH

UV ?= uv
RUN := $(UV) run --frozen

.PHONY: help install lint format typecheck test check demo run compose-up compose-traffic compose-down dashboard-check

help: ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

install: ## create .venv with runtime, OpenAI extra and dev dependencies
	$(UV) sync --frozen --extra openai

lint: ## ruff lint and format check
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format: ## apply ruff formatting and safe fixes
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

typecheck: ## mypy --strict on the package
	$(RUN) mypy

test: ## run the test suite (fake providers only)
	$(RUN) pytest

dashboard-check: ## validate the Grafana dashboard JSON and gateway configs
	$(RUN) python -c "import json; d = json.load(open('deploy/grafana/dashboards/llm-gateway.json')); print('dashboard ok:', len(d['panels']), 'panels')"
	$(RUN) llm-gateway check-config config/gateway.fake.yaml

check: lint typecheck test dashboard-check ## everything CI runs

demo: ## scripted walkthrough against an in-process gateway with fake providers
	$(RUN) python scripts/demo.py

run: ## serve on localhost:8080 with the offline config
	GATEWAY_CONFIG=config/gateway.fake.yaml $(RUN) llm-gateway serve

compose-up: ## gateway + Prometheus + Grafana + Jaeger
	docker compose up --build -d

compose-traffic: ## same, plus a synthetic traffic generator
	docker compose --profile traffic up --build -d

compose-down: ## stop the stack
	docker compose --profile traffic down

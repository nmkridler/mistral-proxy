.PHONY: install run dev test health

install:
	uv sync

run:
	uv run python -m mistral_proxy.app

dev:
	uv run uvicorn mistral_proxy.app:create_app --factory --reload --host 127.0.0.1 --port 8787

test:
	uv run pytest -q

health:
	curl -sS http://127.0.0.1:8787/health && echo

# Contributing

Thanks for taking a look. This is a small reference project, so the bar is "small, clear and tested".

## Setup

```bash
make install    # uv sync with the OpenAI extra and dev tools
make check      # lint, format check, mypy --strict, tests, config and dashboard validation
make demo       # offline walkthrough
```

Nothing in the test suite or the demo needs network access or an API key. Please keep it that way: new behaviour should be testable with `FakeProvider` (use `script`, `fail_with`, `latency_ms` or `stream_fail_after` to inject failures).

## Guidelines

- One concern per change, with a test that fails without it.
- Configuration over code: prices, routes, limits and timeouts belong in the YAML config, not in Python.
- Metric labels must come from config or a small fixed set. Never label by key, user, request id or prompt.
- Never log or trace prompt or response text except through `redaction.preview`.
- Provider adapters must classify every error as transient, unavailable or client, and must leave retries to the gateway (`max_retries=0`).
- British spelling in prose and docs.

## Commit messages

Conventional prefixes (`feat:`, `fix:`, `test:`, `docs:`, `chore:`) with a short imperative summary.

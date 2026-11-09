"""Synthetic traffic for the docker compose stack, so the dashboard has something to show.

Stdlib only (it runs inside the gateway image). Uses the public demo keys from
config/gateway.fake.yaml. Runs until interrupted.

    GATEWAY_URL=http://localhost:8080 python scripts/traffic.py
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request

URL = os.environ.get("GATEWAY_URL", "http://localhost:8080").rstrip("/")
PAUSE_S = float(os.environ.get("TRAFFIC_PAUSE_S", "0.5"))

KEYS = {"search": "gw-demo-search", "batch": "gw-demo-batch", "ops": "gw-demo-ops"}
QUESTIONS = [
    "Summarise the incident timeline for checkout latency.",
    "What changed in the last deploy of the payments service?",
    "Draft a status page update for degraded search.",
    "List three hypotheses for elevated 5xx on the API tier.",
]


def post(team: str, body: dict[str, object]) -> int:
    request = urllib.request.Request(  # noqa: S310 - URL comes from the operator
        f"{URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"authorization": f"Bearer {KEYS[team]}", "content-type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - fixed URL
            response.read()
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return exc.code


def main() -> None:
    rng = random.Random(42)  # noqa: S311 - traffic shape, not security
    n = 0
    while True:
        n += 1
        question = rng.choice(QUESTIONS)
        roll = rng.random()
        if roll < 0.35:
            # Deterministic and repeated: shows up as cache hits.
            status = post(
                "search",
                {
                    "model": "chat-standard",
                    "temperature": 0,
                    "messages": [{"role": "user", "content": question}],
                },
            )
        elif roll < 0.55:
            status = post(
                "search",
                {"model": "chat-flaky", "messages": [{"role": "user", "content": question}]},
            )
        elif roll < 0.75:
            status = post(
                "batch",
                {
                    "model": "chat-economy",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"{question} Contact on-call at oncall@example.com.",
                        }
                    ],
                },
            )
        elif roll < 0.85:
            status = post(
                "search",
                {
                    "model": "chat-standard",
                    "stream": True,
                    "messages": [{"role": "user", "content": question}],
                },
            )
        else:
            status = post(
                "ops",
                {
                    "model": "chat-standard",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": f"{question} #{n}"}],
                },
            )
        print(f"{n:6d} {status}", flush=True)
        time.sleep(PAUSE_S)


if __name__ == "__main__":
    main()

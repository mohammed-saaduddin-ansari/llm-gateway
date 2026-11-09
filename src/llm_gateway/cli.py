"""Command line: run the server and manage team keys.

llm-gateway serve [--host H] [--port P]   start the HTTP server
llm-gateway check-config [PATH]            validate a config file and print a summary
llm-gateway new-key [--prefix gw]          generate a team API key and its SHA-256 digest
llm-gateway hash-key KEY                   print the digest of an existing key
"""

from __future__ import annotations

import argparse
import os
import secrets
import sys

from llm_gateway.config import hash_key, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-gateway")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP server")
    serve.add_argument("--host", default=os.environ.get("GATEWAY_HOST", "127.0.0.1"))
    serve.add_argument("--port", type=int, default=int(os.environ.get("GATEWAY_PORT", "8080")))

    check = sub.add_parser("check-config", help="validate a config file")
    check.add_argument("path", nargs="?", default=os.environ.get("GATEWAY_CONFIG"))

    new = sub.add_parser("new-key", help="generate a team API key")
    new.add_argument("--prefix", default="gw")

    hk = sub.add_parser("hash-key", help="print the SHA-256 digest of a key")
    hk.add_argument("key")

    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "llm_gateway.app:app_from_env",
            factory=True,
            host=args.host,
            port=args.port,
            log_level="warning",
        )
        return 0

    if args.command == "check-config":
        if not args.path:
            print("give a path or set GATEWAY_CONFIG", file=sys.stderr)
            return 2
        cfg = load_config(args.path)
        print(
            f"ok: {len(cfg.providers)} providers, {len(cfg.routes)} routes, {len(cfg.teams)} teams"
        )
        for route in cfg.routes:
            chain = " -> ".join(t.key for t in route.targets)
            print(f"  {route.alias} [{route.tier}]: {chain}")
        return 0

    if args.command == "new-key":
        key = f"{args.prefix}-{secrets.token_urlsafe(32)}"
        print(f"key:    {key}")
        print(f"sha256: {hash_key(key)}")
        print("Give the key to the team once; put only the sha256 in config.", file=sys.stderr)
        return 0

    print(hash_key(args.key))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

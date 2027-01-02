"""Serve one Mind2Act evaluator using the repository WebSocket transport."""

import argparse
import asyncio
import json
from pathlib import Path

from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from ..model import Model


async def serve(args):
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Loading {args.checkpoint}, waiting for {directory}/config/e2e.json", flush=True)
    policy = Model(
        dict(
            bench_name="Mind2Act",
            ckpt_name=args.checkpoint,
            backbone_config=args.backbone_config,
            model_id=args.model_id,
            source_commit=args.source_commit,
            pitch=args.pitch,
        )
    )
    info = policy.adapter.identity
    server = PolicyServer(policy, PolicyServerConfig(host=args.host, port=args.port, ws_ping_timeout_s=300.0))
    await server.start()
    try:
        connection = dict(
            transport="xpolicy-rpc",
            url=args.advertised_url or server.url,
            timeout_s=300.0,
            expected_identity=info,
        )
        if args.client_source_root:
            connection["source_root"] = args.client_source_root
        dest = directory / "config"
        dest.mkdir()
        temp = dest / "e2e.tmp"
        temp.write_text(json.dumps(connection, indent=2) + "\n")
        temp.replace(dest / "e2e.json")
        print(f"Ready on {server.url}. Stop with touch {directory}/shutdown", flush=True)
        while not (directory / "shutdown").exists():
            await asyncio.sleep(0.5)
    finally:
        await server.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Absolute steps_N directory or checkpoint name")
    parser.add_argument("--backbone-config", type=Path, required=True, help="Qwen3.5-4B config.json")
    parser.add_argument(
        "--run-dir", required=True, type=Path, help="New directory for the generated e2e.json"
    )
    parser.add_argument("--model-id")
    parser.add_argument("--source-commit", help="Full commit for a source export without .git")
    parser.add_argument("--pitch", choices=("auto", "30", "35"), default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--advertised-url", help="URL as seen by a remote evaluator")
    parser.add_argument("--client-source-root", help="Evaluator's own pinned XPolicyLab path")
    asyncio.run(serve(parser.parse_args()))


if __name__ == "__main__":
    main()

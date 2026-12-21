"""Serve batched RoboDojo requests with the WAX inference checkpoint."""
import argparse
import logging
import sys
from pathlib import Path

from .checkpoint_identity import MANIFEST_SHA256, assert_checkpoint_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0,cuda:1")
    parser.add_argument("--port", default=5694, type=int)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    assert_checkpoint_manifest(args.checkpoint)
    sys.path.insert(0, str(Path(__file__).resolve().parent / "runtime"))
    from wax.server.robodojo_wax_policy_wrapper import RoboDojoWAXPolicyServerWrapper
    from wax.server.tools.websocket_policy_server import WebsocketPolicyServer

    logging.basicConfig(level=logging.INFO)
    policy = RoboDojoWAXPolicyServerWrapper(
        args.checkpoint, device=args.device, action_num_inference_steps=20,
    )
    metadata = {**policy.metadata, "checkpoint_manifest_sha256": MANIFEST_SHA256}
    WebsocketPolicyServer(
        policy, host=args.host, port=args.port, max_batch_size=16, batch_timeout_ms=20,
        metadata=metadata,
    ).serve_forever()


if __name__ == "__main__":
    main()

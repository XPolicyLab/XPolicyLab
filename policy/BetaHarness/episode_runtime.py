"""Bind a single public demo and a private, disposable review link to the frozen runtime."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
from urllib.parse import urlsplit
import re

from betaharness.demo_reference import example_folder
from betaharness.hosts.staged_adapter import StagedAdapter, _play, project
from betaharness.responses_transport import EpisodeLog

from .review_gateway import review_service


def public_folder(entry):
    """Only use the public entry for finding this episode's official example."""
    if entry is None or entry == "":
        return None
    here = Path(__file__).resolve().parent
    custom = os.getenv("BETAHARNESS_DATA_ROOT")
    local = here / "official/data/RoboDojo"
    public = here.parents[2] / "data/RoboDojo"
    if custom:
        root = Path(custom).expanduser()
        if not root.is_absolute() or ".." in root.parts:
            raise ValueError("BETAHARNESS_DATA_ROOT must be an absolute RoboDojo data directory")
    else:
        root = local if local.is_dir() else public
    return str(example_folder(root, entry))


def validate_service(endpoint, key):
    """Keep secrets out of URLs and allow cleartext only on loopback."""
    parts = urlsplit(endpoint or "")
    if (not parts.hostname or parts.username is not None or parts.password is not None or
            parts.fragment or parts.query or "\\" in endpoint or any(c.isspace() for c in endpoint) or
            (parts.scheme != "https" and not (parts.scheme == "http" and
             parts.hostname in {"127.0.0.1", "::1", "localhost"}))):
        raise ValueError("configure BETAHARNESS_BASE_URL with a trusted HTTPS Responses endpoint")
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", key) or key in {
            "BETAHARNESS_PUBLIC_DEMO_DIR", "BETAHARNESS_REVIEW_INBOX", "BETAHARNESS_BASE_URL",
            "BETAHARNESS_API_KEY_ENV", "BETAHARNESS_CODEX_BIN", "BETAHARNESS_PROJECTION_TOKEN",
            "BETAHARNESS_PROMPT_CACHE_KEY", "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY",
            "https_proxy", "http_proxy", "all_proxy", "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR"}:
        raise ValueError("invalid credential environment variable")
    if not os.environ.get(key, "").strip():
        raise ValueError("missing gateway credential for the configured environment variable")


def run_episode(bridge, options, directory):
    # Executed in EpisodeWorker's isolated spawn child. Nothing is exported to
    # the evaluator, inherited from a prior episode, or shared across servers.
    options = dict(options)
    folder = options.pop("demo_folder")
    os.environ.pop("BETAHARNESS_PUBLIC_DEMO_DIR", None)
    if folder:
        os.environ["BETAHARNESS_PUBLIC_DEMO_DIR"] = folder
    with tempfile.TemporaryDirectory(prefix="review-", dir=directory / "private") as private:
        os.environ["BETAHARNESS_REVIEW_INBOX"] = private
        try:
            log = EpisodeLog(directory, options["api_key_env"])
            options["response_log"] = log
            with review_service(Path(private), options["base_url"], options["api_key_env"], log):
                return _play(bridge, options, directory)
        finally:
            os.environ.pop("BETAHARNESS_PUBLIC_DEMO_DIR", None)
            os.environ.pop("BETAHARNESS_REVIEW_INBOX", None)


class OfficialAdapter(StagedAdapter):
    """Supply the existing one-shot worker with its launch function before begin()."""
    @staticmethod
    def project_observation(obs):
        # The standard adapter requires synchronous USD camera captures. The
        # public projector still checks lag, camera axes, intrinsics and shape.
        return project(obs, synchronized_usd=True)

    def __init__(self, settings, root, binding, demo_folder):
        super().__init__(settings, root, 1.0, binding=binding)
        self.worker.run = run_episode
        self.worker.options["demo_folder"] = demo_folder

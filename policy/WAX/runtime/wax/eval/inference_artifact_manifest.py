"""Model-agnostic, tamper-evident inference artifact manifests."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from omegaconf import OmegaConf
from safetensors import safe_open

ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"
ARTIFACT_MANIFEST_VERSION = "wax_inference_artifact_v2"
LEGACY_ARTIFACT_MANIFEST_VERSION = "wax_inference_artifact_v1"
MODEL_WEIGHTS_FILENAME = "model.safetensors"
RESOLVED_CONFIG_FILENAME = "inference_config.yaml"

_REQUIRED_FILE_ROLES = frozenset({"model_weights", "resolved_config"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def build_safetensors_inventory(path: str | Path) -> dict[str, Any]:
    """Build a state-dict identity without loading tensor values."""

    try:
        with safe_open(path, framework="pt", device="cpu") as file:
            entries = [
                {
                    "name": name,
                    "shape": list(file.get_slice(name).get_shape()),
                    "dtype": file.get_slice(name).get_dtype(),
                }
                for name in file.keys()
            ]
    except Exception as error:
        raise ValueError(
            f"Cannot inventory invalid safetensors model-state: {path}."
        ) from error
    if not entries:
        raise ValueError("Safetensors model-state contains no tensors.")
    return _inventory_identity(entries)


def load_artifact_manifest(
    artifact_dir: str | Path,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Load a manifest and verify every bound file before model construction."""

    root = _resolve_artifact_root(artifact_dir)
    manifest_path = root / ARTIFACT_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing required artifact manifest: {manifest_path}."
        )
    try:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json,
        )
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid artifact manifest JSON: {manifest_path}."
        ) from error
    if not isinstance(manifest, dict):
        raise ValueError("Artifact manifest root must be a JSON object.")
    return manifest, validate_artifact_manifest(manifest, root)


def validate_artifact_manifest(
    manifest: Mapping[str, Any],
    artifact_dir: str | Path,
) -> dict[str, Path]:
    """Validate generic artifact structure, hashes, and portable paths."""

    root = _resolve_artifact_root(artifact_dir)
    version = manifest.get("version")
    if version not in {
        ARTIFACT_MANIFEST_VERSION,
        LEGACY_ARTIFACT_MANIFEST_VERSION,
    }:
        raise ValueError(f"Unsupported artifact manifest version: {version!r}.")
    expected_hash = manifest.get("manifest_sha256")
    if not _is_sha256(expected_hash) or expected_hash != _manifest_sha256(manifest):
        raise ValueError("Artifact manifest SHA-256 does not match its contents.")

    model = _validate_model(manifest.get("model"))
    codec = _validate_action_codec(manifest.get("action_codec"))
    if model["action_horizon"] != codec["horizon"]:
        raise ValueError("Artifact model and action codec horizons do not match.")
    if version == ARTIFACT_MANIFEST_VERSION:
        _validate_model_setting(manifest.get("model_setting"))
        assets = _validate_assets(manifest.get("assets"), root=root)
    else:
        assets = _validate_legacy_assets(manifest, root=root)
    _validate_optional_mapping(manifest.get("sampler"), name="sampler")

    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise ValueError("Artifact files must be a mapping.")
    missing_roles = sorted(_REQUIRED_FILE_ROLES - set(files))
    if missing_roles:
        raise ValueError(f"Artifact files are missing required roles: {missing_roles}.")
    if version == ARTIFACT_MANIFEST_VERSION:
        extra_roles = sorted(set(files) - _REQUIRED_FILE_ROLES)
        if extra_roles:
            raise ValueError(f"V2 artifact files contain unsupported roles: {extra_roles}.")
        if model["weight_format"] != "safetensors":
            raise ValueError("V2 artifact model weight_format must be safetensors.")

    resolved_files: dict[str, Path] = {}
    seen_paths: set[Path] = set()
    for role, entry in sorted(files.items()):
        if not isinstance(role, str) or not role:
            raise ValueError("Artifact file roles must be non-empty strings.")
        resolved = _validate_file_entry(root, entry, role=role)
        if resolved in seen_paths:
            raise ValueError("Artifact file roles must reference distinct files.")
        seen_paths.add(resolved)
        resolved_files[role] = resolved

    weight_path = resolved_files["model_weights"]
    if version == ARTIFACT_MANIFEST_VERSION:
        if weight_path != root / MODEL_WEIGHTS_FILENAME:
            raise ValueError(f"V2 artifact model_weights must be {MODEL_WEIGHTS_FILENAME!r}.")
        if resolved_files["resolved_config"] != root / RESOLVED_CONFIG_FILENAME:
            raise ValueError(f"V2 artifact resolved_config must be {RESOLVED_CONFIG_FILENAME!r}.")
    if model["weight_format"] == "safetensors":
        if weight_path.suffix != ".safetensors":
            raise ValueError(
                "Artifact model weight format does not match the model_weights filename."
            )
        _validate_safetensors_weights(weight_path, model)
    _validate_resolved_config(resolved_files["resolved_config"])
    if not all(path.is_relative_to(root) for path in assets.values()):
        raise ValueError("Artifact asset directory escapes the artifact root.")
    return resolved_files


def resolve_artifact_asset_dir(
    manifest: Mapping[str, Any],
    artifact_dir: str | Path,
    *,
    role: str = "model",
) -> Path:
    """Return one already-bound asset directory for v2 or legacy artifacts."""

    root = _resolve_artifact_root(artifact_dir)
    if manifest.get("version") == LEGACY_ARTIFACT_MANIFEST_VERSION:
        if role != "model":
            raise KeyError(f"Legacy artifact does not define asset role {role!r}.")
        return _validate_legacy_assets(manifest, root=root)["model"]
    assets = manifest.get("assets")
    if not isinstance(assets, Mapping) or role not in assets:
        raise KeyError(f"Artifact does not define asset role {role!r}.")
    identity = assets[role]
    directory, _ = _validate_directory_identity(identity, name=role, root=root)
    return directory


def _validate_model(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Artifact model identity must be a mapping.")
    required = {
        "framework",
        "action_dim",
        "action_horizon",
        "checkpoint_kind",
        "weight_format",
        "state_dict",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"Artifact model identity is missing fields: {missing}.")
    for field in ("framework", "checkpoint_kind", "weight_format"):
        if not isinstance(value[field], str) or not value[field]:
            raise ValueError(f"Artifact model {field} must be a non-empty string.")
    for field in ("action_dim", "action_horizon"):
        item = value[field]
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError(f"Artifact model {field} must be a positive integer.")
    _validate_state_dict_identity(value["state_dict"])
    return value


def _validate_model_setting(value: Any) -> None:
    if not isinstance(value, Mapping) or set(value) != {"name", "parameters"}:
        raise ValueError("Artifact model_setting requires name and parameters.")
    if not isinstance(value["name"], str) or not value["name"]:
        raise ValueError("Artifact model_setting name must be a non-empty string.")
    if not isinstance(value["parameters"], Mapping):
        raise ValueError("Artifact model_setting parameters must be a mapping.")


def _validate_action_codec(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Artifact action_codec must be a mapping.")
    version = value.get("version")
    horizon = value.get("horizon")
    if not isinstance(version, str) or not version:
        raise ValueError("Artifact action_codec version must be a non-empty string.")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("Artifact action_codec horizon must be a positive integer.")
    return value


def _validate_optional_mapping(value: Any, *, name: str) -> None:
    if value is not None and not isinstance(value, Mapping):
        raise ValueError(f"Artifact {name} must be a mapping when present.")


def _validate_assets(value: Any, *, root: Path) -> dict[str, Path]:
    if not isinstance(value, Mapping):
        raise ValueError("Artifact assets must be a mapping.")
    resolved = {}
    for name, identity in value.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Artifact asset roles must be non-empty strings.")
        directory, _ = _validate_directory_identity(identity, name=name, root=root)
        resolved[name] = directory
    return resolved


def _validate_legacy_assets(
    manifest: Mapping[str, Any],
    *,
    root: Path,
) -> dict[str, Path]:
    processor_dir, processor_files = _validate_directory_identity(
        manifest.get("processor"),
        name="processor",
        root=root,
        expected_kind="local_huggingface_assets",
        require_exact=False,
    )
    tokenizer_dir, tokenizer_files = _validate_directory_identity(
        manifest.get("tokenizer"),
        name="tokenizer",
        root=root,
        expected_kind="local_huggingface_assets",
        require_exact=False,
    )
    if processor_dir != tokenizer_dir:
        raise ValueError(
            "Legacy processor and tokenizer assets must share one directory."
        )
    actual = _list_directory_files(processor_dir)
    expected = processor_files | tokenizer_files
    if actual != expected:
        raise ValueError(
            "Artifact asset directory contains unbound or missing files; "
            f"expected={sorted(expected)}, actual={sorted(actual)}."
        )
    return {"model": processor_dir}


def _validate_directory_identity(
    value: Any,
    *,
    name: str,
    root: Path,
    expected_kind: str = "local_directory",
    require_exact: bool = True,
) -> tuple[Path, set[str]]:
    if not isinstance(value, Mapping) or set(value) != {
        "kind",
        "path",
        "files",
        "sha256",
    }:
        raise ValueError(
            f"Artifact {name} identity requires kind, path, files, and sha256."
        )
    if value["kind"] != expected_kind:
        raise ValueError(f"Unsupported artifact {name} kind: {value['kind']!r}.")
    files = value["files"]
    if not isinstance(files, Mapping) or not files:
        raise ValueError(f"Artifact {name} must bind at least one file.")
    if not _is_sha256(value["sha256"]) or value["sha256"] != _asset_identity_sha256(value):
        raise ValueError(f"Artifact {name} identity SHA-256 does not match.")

    directory = _resolve_relative_directory(root, value["path"])
    if not directory.is_dir() or directory.is_symlink():
        raise FileNotFoundError(f"Artifact {name} directory is missing or invalid.")
    expected_names = set()
    for filename, entry in files.items():
        path = _resolve_asset_file(directory, filename, name=name)
        expected_names.add(filename)
        if not isinstance(entry, Mapping) or set(entry) != {
            "size_bytes",
            "sha256",
        }:
            raise ValueError(f"Artifact {name} file {filename!r} is invalid.")
        size = entry["size_bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"Artifact {name} file {filename!r} has invalid size.")
        if path.stat().st_size != size or _file_sha256(path) != entry["sha256"]:
            raise ValueError(f"Artifact {name} file {filename!r} identity mismatch.")
    actual_names = _list_directory_files(directory)
    if require_exact and actual_names != expected_names:
        raise ValueError(
            f"Artifact {name} contains unbound or missing files; "
            f"expected={sorted(expected_names)}, actual={sorted(actual_names)}."
        )
    return directory, expected_names


def _validate_safetensors_weights(path: Path, model: Mapping[str, Any]) -> None:
    try:
        actual = build_safetensors_inventory(path)
    except ValueError as error:
        raise ValueError(
            "Artifact model_weights is not a valid safetensors model state."
        ) from error
    if actual != model["state_dict"]:
        raise ValueError(
            "Artifact model_weights state-dict inventory does not match the published model identity."
        )


def _validate_resolved_config(path: Path) -> None:
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(config, Mapping):
        raise ValueError("Resolved artifact config must be a mapping.")
    private_paths = sorted(_find_absolute_strings(config))
    if private_paths:
        raise ValueError(
            f"Resolved artifact config contains absolute paths at: {private_paths}."
        )


def _validate_file_entry(root: Path, entry: Any, *, role: str) -> Path:
    if not isinstance(entry, Mapping) or set(entry) != {
        "path",
        "size_bytes",
        "sha256",
    }:
        raise ValueError(
            f"Artifact file role {role!r} requires path, size_bytes, and sha256."
        )
    path = _resolve_bound_file(root, entry["path"], role=role)
    size = entry["size_bytes"]
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"Artifact file role {role!r} has invalid size_bytes.")
    if path.stat().st_size != size:
        raise ValueError(f"Artifact file size mismatch for role {role!r}.")
    expected_hash = entry["sha256"]
    if not _is_sha256(expected_hash) or _file_sha256(path) != expected_hash:
        raise ValueError(f"Artifact file SHA-256 mismatch for role {role!r}.")
    return path


def _resolve_artifact_root(artifact_dir: str | Path) -> Path:
    root = Path(artifact_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Artifact directory does not exist: {root}.")
    return root.resolve()


def _resolve_relative_directory(root: Path, value: Any) -> Path:
    if not isinstance(value, str):
        raise ValueError("Artifact asset path must be a relative directory string.")
    pure = _validate_relative_path(value, name="Artifact asset path")
    candidate = root.joinpath(*pure.parts)
    try:
        candidate.resolve().relative_to(root)
    except ValueError as error:
        raise ValueError("Artifact asset path escapes the artifact directory.") from error
    return candidate


def _resolve_bound_file(root: Path, value: Any, *, role: str) -> Path:
    raw = value.as_posix() if isinstance(value, Path) else value
    if not isinstance(raw, str):
        raise ValueError(
            f"Artifact file role {role!r} requires a relative path string."
        )
    pure = _validate_relative_path(raw, name=f"Artifact file role {role!r}")
    path = root.joinpath(*pure.parts)
    if path.is_symlink():
        raise ValueError(f"Artifact file role {role!r} must not be a symlink.")
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Missing artifact file for role {role!r}: {raw}."
        ) from error
    except ValueError as error:
        raise ValueError(
            f"Artifact file role {role!r} escapes the artifact directory."
        ) from error
    if not resolved.is_file():
        raise ValueError(
            f"Artifact file role {role!r} is not a regular file: {raw}."
        )
    if resolved.name == ARTIFACT_MANIFEST_FILENAME:
        raise ValueError("The artifact manifest cannot bind itself as a file.")
    return resolved


def _resolve_asset_file(directory: Path, value: Any, *, name: str) -> Path:
    if not isinstance(value, str):
        raise ValueError(f"Artifact {name} filenames must be strings.")
    pure = _validate_relative_path(value, name=f"Artifact {name} filename")
    path = directory.joinpath(*pure.parts)
    if path.is_symlink():
        raise ValueError(f"Artifact {name} file must not be a symlink: {value}.")
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(directory)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Artifact {name} file is missing: {value}."
        ) from error
    except ValueError as error:
        raise ValueError(f"Artifact {name} file escapes its directory.") from error
    if not resolved.is_file():
        raise ValueError(f"Artifact {name} entry is not a regular file: {value}.")
    return resolved


def _validate_relative_path(value: str, *, name: str) -> PurePosixPath:
    pure = PurePosixPath(value)
    if (
        pure.is_absolute()
        or not pure.parts
        or pure.parts == (".",)
        or ".." in pure.parts
        or "\\" in value
        or re.match(r"^[A-Za-z]:", value)
    ):
        raise ValueError(f"{name} must stay inside the artifact directory.")
    return pure


def _list_directory_files(directory: Path) -> set[str]:
    names = set()
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Artifact assets must not contain symlinks: {path}.")
        if path.is_file():
            names.add(path.relative_to(directory).as_posix())
    return names


def _file_sha256(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    sidecar = path.with_name(path.name + ".sha256")
    if sidecar.is_file():
        cached = sidecar.read_text(encoding="utf-8").strip().split()
        if cached and _SHA256_RE.fullmatch(cached[0].lower()):
            return cached[0].lower()
    digest = hashlib.sha256()
    with path.open("rb") as file:
        before = os.fstat(file.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"Artifact hash input is not a regular file: {path}.")
        while chunk := file.read(chunk_size):
            digest.update(chunk)
        after = os.fstat(file.fileno())
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise RuntimeError(f"Artifact file changed while hashing: {path}.")
    return digest.hexdigest()


def _asset_identity_sha256(value: Mapping[str, Any]) -> str:
    return _canonical_sha256(
        {key: value[key] for key in ("kind", "path", "files")}
    )


def _manifest_sha256(manifest: Mapping[str, Any]) -> str:
    return _canonical_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _inventory_identity(entries: list[dict[str, Any]]) -> dict[str, Any]:
    normalized = sorted(entries, key=lambda entry: entry["name"])
    total_numel = sum(
        int(np.prod(entry["shape"], dtype=np.int64))
        for entry in normalized
    )
    return {
        "tensor_count": len(normalized),
        "total_numel": total_numel,
        "sha256": hashlib.sha256(
            json.dumps(
                normalized,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    }


def _validate_state_dict_identity(value: Any) -> None:
    if not isinstance(value, Mapping) or set(value) != {
        "tensor_count",
        "total_numel",
        "sha256",
    }:
        raise ValueError(
            "Artifact state_dict identity requires tensor_count, total_numel, and sha256."
        )
    for field in ("tensor_count", "total_numel"):
        item = value[field]
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError(
                f"Artifact state_dict {field} must be a positive integer."
            )
    if not _is_sha256(value["sha256"]):
        raise ValueError("Artifact state_dict identity requires a valid SHA-256.")


def _find_absolute_strings(value: Any, prefix: str = "") -> list[str]:
    matches: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            matches.extend(_find_absolute_strings(child, child_prefix))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            matches.extend(_find_absolute_strings(child, f"{prefix}[{index}]"))
    elif isinstance(value, str) and (
        Path(value).is_absolute() or re.match(r"^[A-Za-z]:[\\/]", value)
    ):
        matches.append(prefix)
    return matches


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Artifact manifest contains duplicate JSON key {key!r}.")
        result[key] = value
    return result


def _reject_nonfinite_json(value: str) -> None:
    raise ValueError(f"Artifact JSON contains non-finite value {value!r}.")

"""Same-topology update-boundary checkpoints for Open WAM.

Provenance:
    Internal source: archived NOE extraction (F061).
    Source SHA256: 7e6a074661670cbbf604889b8aa3d2ca7c9af121d131a881323e5df0c1a03d05.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F061 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import json
import os
import random
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from stat import S_ISREG

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .actions import EEF_DIM, HYBRID_DIM
from .artifacts import canonical_bytes, sha256_file
from .training import TorchEngine, Zero2Engine

_FORMAT = "open_wam_full_state_v1"
WEIGHTS_FORMAT = "open_wam_model_weights_v1"
WEIGHTS_FILE = "model.pt"
_NATIVE = "native"
_CLIENT_KEY = "open_wam_resume"


def eef16_finetune_state(state, *, profiles=(), profile=None):
    """Extract one Hybrid30 checkpoint's EEF action IO and shared backbone.

    Provenance:
        Extracted from archived NOE source::eef16_finetune_state; see module provenance (F061).
    """
    prefix = "denoiser.mot.mixtures.action."
    result = dict(state)
    if profiles:
        if profile not in profiles:
            raise ValueError("Select a trained projection profile for EEF transfer")
        index = profiles.index(profile)
        for name, input_dim, output_dim in (
            ("action_encoder", HYBRID_DIM, None),
            ("head", None, HYBRID_DIM),
        ):
            base = prefix + name
            weights = result.pop(base + ".fc.weight")
            bias = result.pop(base + ".bias.weight")
            if input_dim is None:
                input_dim = weights.shape[1] // output_dim
            if output_dim is None:
                output_dim = weights.shape[1] // input_dim
            if weights.shape != (
                len(profiles),
                input_dim * output_dim,
            ) or bias.shape != (len(profiles), output_dim):
                raise ValueError(f"Invalid checkpoint projection bank: {name}")
            result[base + ".weight"] = weights[index].reshape(input_dim, output_dim).T
            result[base + ".bias"] = bias[index]
    elif profile is not None:
        raise ValueError("Shared checkpoint does not use a projection profile")

    for key, axis in (
        (prefix + "action_encoder.weight", 1),
        (prefix + "head.weight", 0),
        (prefix + "head.bias", 0),
        ("denoiser.proprio_encoder.weight", 1),
    ):
        value = result[key]
        if value.shape[axis] != HYBRID_DIM:
            raise ValueError(f"Expected a Hybrid30 checkpoint at {key}")
        result[key] = value.narrow(axis, 0, EEF_DIM).contiguous()
    return result


def _rank_world():
    """Retain the source ``_rank_world`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_rank_world; see module provenance (F061).
    """
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def _checked(work):
    """Reach the same decision on all ranks before the next backend collective.

    Provenance:
        Extracted from archived NOE source::_checked; see module provenance (F061).
    """
    result = None
    failure = None
    try:
        result = work()
    except Exception as exc:
        if _rank_world()[1] == 1:
            raise
        failure = f"{type(exc).__name__}: {exc}"
    if _rank_world()[1] > 1:
        failures = [None] * _rank_world()[1]
        dist.all_gather_object(failures, failure)
        if any(failures):
            raise RuntimeError(f"Checkpoint check failed by rank: {failures}")
    return result


def _agreement(value):
    """Retain the source ``_agreement`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_agreement; see module provenance (F061).
    """
    _, world = _rank_world()
    if world > 1:
        candidates = [None] * world
        dist.all_gather_object(candidates, value)
        if any(candidate != value for candidate in candidates):
            raise ValueError("Ranks disagree on checkpoint path or contract")


def _rng(device):
    """Retain the source ``_rng`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_rng; see module provenance (F061).
    """
    name, keys, pos, has_gauss, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, has_gauss, gaussian),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device)
        if device.type == "cuda"
        else None,
    }


def _restore_rng(state, device):
    """Retain the source ``_restore_rng`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_restore_rng; see module provenance (F061).
    """
    random.setstate(state["python"])
    name, keys, pos, has_gauss, gaussian = state["numpy"]
    np.random.set_state(
        (name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, gaussian)
    )
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def _rng_name(rank):
    """Retain the source ``_rng_name`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_rng_name; see module provenance (F061).
    """
    return f"rng_{rank:05d}.pt"


def _regular_size(path):
    """Retain the source ``_regular_size`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_regular_size; see module provenance (F061).
    """
    st = path.lstat()
    if not S_ISREG(st.st_mode) or st.st_size < 1:
        raise ValueError(f"Checkpoint payload is not a nonempty regular file: {path}")
    return st.st_size


def _torch_save_new(value, path):
    """Retain the source ``_torch_save_new`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_torch_save_new; see module provenance (F061).
    """
    with path.open("xb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())


def _publish_ready(path, manifest):
    """Retain the source ``_publish_ready`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_publish_ready; see module provenance (F061).
    """
    pending = path / ".READY.pending"
    with pending.open("xb") as stream:
        stream.write(canonical_bytes(manifest))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path / "READY")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _model(engine):
    """Retain the source ``_model`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_model; see module provenance (F061).
    """
    model = engine.model
    return model.module if isinstance(model, DistributedDataParallel) else model


def _backend(engine):
    """Retain the source ``_backend`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_backend; see module provenance (F061).
    """
    if isinstance(engine, Zero2Engine):
        return "deepspeed_zero2_bf16"
    if isinstance(engine, TorchEngine):
        return "torch_adamw"
    raise TypeError("Unknown checkpoint engine")


def _optimizer(engine):
    # Validate the actual Adam state, not DeepSpeed's public update counter.
    """Retain the source ``_optimizer`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_optimizer; see module provenance (F061).
    """
    opt = (
        engine.optimizer.optimizer
        if isinstance(engine, Zero2Engine)
        else engine.optimizer
    )
    if not isinstance(opt, torch.optim.AdamW):
        raise TypeError("Expected the recipe's native torch AdamW")
    return opt


def _validate_engine(engine, plan, recipe, update):
    """Retain the source ``_validate_engine`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_validate_engine; see module provenance (F061).
    """
    if engine.completed_updates != update:
        raise ValueError("Checkpoint cursor differs from actual engine updates")
    zero = isinstance(engine, Zero2Engine)
    if zero:
        native = engine.model
        if (
            native.global_samples != update * plan.global_batch
            or native.micro_steps % plan.accumulation != 0
            or native.skipped_steps != 0
        ):
            raise ValueError(
                "ZeRO counters do not describe a completed update boundary"
            )
    opt = _optimizer(engine)
    if update == 0:
        if opt.state:
            raise ValueError("Restore requires a fresh optimizer")
        return
    for group in opt.param_groups:
        if (
            group["lr"] != recipe.lr_for_update(update)
            or tuple(group["betas"]) != recipe.betas
            or group["weight_decay"] != recipe.weight_decay
        ):
            raise ValueError("Saved AdamW hyperparameters do not match the schedule")
        for param in group["params"]:
            state = opt.state.get(param, {})
            if (
                (zero and param.dtype != torch.float32)
                or "step" not in state
                or float(state["step"]) != update
                or any(
                    key not in state
                    or state[key].shape != param.shape
                    or state[key].dtype != param.dtype
                    for key in ("exp_avg", "exp_avg_sq")
                )
            ):
                raise ValueError(
                    "AdamW moments or update clock are missing or inconsistent"
                )


def _inventory(path, backend, world):
    """Inventory native file names/sizes, without rereading model tensors.

    Provenance:
        Extracted from archived NOE source::_inventory; see module provenance (F061).
    """
    if backend == "torch_adamw":
        return {"model.pt": _regular_size(path / "model.pt")}
    names = {"mp_rank_00_model_states.pt"} | {
        f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt" for rank in range(world)
    }
    native = path / _NATIVE
    if native.is_symlink() or {p.name for p in native.iterdir()} != names:
        raise ValueError(
            "Native checkpoint does not contain exactly the expected ZeRO shards"
        )
    return {f"{_NATIVE}/{name}": _regular_size(native / name) for name in sorted(names)}


class Checkpoints:
    """No topology conversion; use only checkpoints from this trusted run.

    Identity hashes bind immutable config, implementation, population,
    normalizer, model/encoder assets and runtime. The launcher supplies them.
    READY binds rank RNG content and the exact native file inventory. It is
    not a full byte-for-byte audit of the large native tensor files.

    Provenance:
        Extracted from archived NOE source::Checkpoints; see module provenance (F061).
    """

    def __init__(self, plan, recipe, identity):
        """Retain the source ``Checkpoints.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Checkpoints.__init__; see module provenance (F061).
        """
        required = {"config", "code", "population", "normalizer", "assets", "runtime"}
        if not required <= identity.keys() or any(
            not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
            for digest in identity.values()
        ):
            raise ValueError("Checkpoint identity requires pinned SHA-256 digests")
        self.plan, self.recipe = plan, recipe
        self._recipe = json.loads(
            canonical_bytes(
                {
                    "identity": dict(identity),
                    "batch": asdict(plan),
                    "optimizer": asdict(recipe),
                }
            )
        )

    def _contract(self, backend, update):
        """Retain the source ``Checkpoints._contract`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Checkpoints._contract; see module provenance
            (F061).
        """
        if backend not in {"deepspeed_zero2_bf16", "torch_adamw"}:
            raise ValueError("Unsupported checkpoint backend")
        if type(update) is not int or not 1 <= update <= self.recipe.total_updates:
            raise ValueError("Checkpoint update is outside the training schedule")
        return {
            "format": _FORMAT,
            "backend": backend,
            "recipe": self._recipe,
            "update": update,
            "samples_seen": update * self.plan.global_batch,
        }

    def _location(self, path):
        """Retain the source ``Checkpoints._location`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Checkpoints._location; see module provenance
            (F061).
        """
        rank, world = _rank_world()
        if world != self.plan.world_size:
            raise ValueError("Checkpoint world size differs from the process group")
        path = Path(path).absolute()
        if path.is_symlink():
            raise ValueError("Checkpoint path must not be a symlink")
        return path, rank, world

    def save(self, path, engine, *, update):
        """Retain the source ``Checkpoints.save`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Checkpoints.save; see module provenance (F061).
        """
        path, rank, world = _checked(lambda: self._location(path))
        contract = _checked(lambda: self._contract(_backend(engine), update))
        _agreement((str(path), contract))
        _checked(lambda: _validate_engine(engine, self.plan, self.recipe, update))
        _checked(lambda: path.mkdir() if rank == 0 else None)
        rng = _checked(lambda: _rng(engine.device))
        backend = contract["backend"]
        try:
            _checked(lambda: _torch_save_new(rng, path / _rng_name(rank)))
            if isinstance(engine, Zero2Engine):
                # This API is collective; every rank must call it with the same tag.
                if not engine.model.save_checkpoint(
                    str(path),
                    tag=_NATIVE,
                    client_state={_CLIENT_KEY: contract},
                    save_latest=False,
                ):
                    raise RuntimeError("DeepSpeed failed to save full optimizer state")
            else:

                def save_torch():
                    """Retain the source ``Checkpoints.save.save_torch`` implementation with documented adaptations.

                    Provenance:
                        Extracted from archived NOE source::Checkpoints.save.save_torch; see module provenance
                        (F061).
                    """
                    if rank == 0:
                        _torch_save_new(
                            {
                                _CLIENT_KEY: contract,
                                "model": _model(engine).state_dict(),
                                "optimizer": engine.optimizer.state_dict(),
                            },
                            path / "model.pt",
                        )

                _checked(save_torch)

            def publish():
                """Retain the source ``Checkpoints.save.publish`` implementation with documented adaptations.

                Provenance:
                    Extracted from archived NOE source::Checkpoints.save.publish; see module provenance
                    (F061).
                """
                if rank == 0:
                    files = _inventory(path, backend, world)
                    rng_sha = {}
                    for i in range(world):
                        name = _rng_name(i)
                        _regular_size(path / name)
                        rng_sha[name] = sha256_file(path / name)
                    _publish_ready(
                        path,
                        {"contract": contract, "files": files, "rng_sha256": rng_sha},
                    )

            _checked(publish)
        finally:
            # Checkpoint IO must not change the next training noise draw.
            _restore_rng(rng, engine.device)

    def save_weights(self, path, engine, *, update):
        """Publish portable module weights without optimizer or RNG state.

        Provenance:
            Extracted from archived NOE source::Checkpoints.save_weights; see module provenance
            (F061).
        """
        path, rank, _ = _checked(lambda: self._location(path))
        full = _checked(lambda: self._contract(_backend(engine), update))
        contract = dict(full, format=WEIGHTS_FORMAT, backend="module")
        _agreement((str(path), contract))
        _checked(lambda: _validate_engine(engine, self.plan, self.recipe, update))
        rng = _checked(lambda: _rng(engine.device))
        try:

            def publish():
                """Retain the source ``Checkpoints.save_weights.publish`` implementation with documented adaptations.

                Provenance:
                    Extracted from archived NOE source::Checkpoints.save_weights.publish; see module
                    provenance (F061).
                """
                if rank == 0:
                    path.mkdir()
                    model = (
                        engine.model.module
                        if isinstance(engine, Zero2Engine)
                        else _model(engine)
                    )
                    state = {
                        name: value.detach().cpu()
                        for name, value in model.state_dict().items()
                    }
                    payload = path / WEIGHTS_FILE
                    _torch_save_new({"contract": contract, "model": state}, payload)
                    _publish_ready(
                        path,
                        {
                            "contract": contract,
                            "files": {WEIGHTS_FILE: _regular_size(payload)},
                        },
                    )

            _checked(publish)
        finally:
            _restore_rng(rng, engine.device)

    def prune_resume(self, latest, *, backend, keep_last):
        """Prune only older, published full-state checkpoints owned by this run.

        Provenance:
            Extracted from archived NOE source::Checkpoints.prune_resume; see module provenance
            (F061).
        """
        latest, rank, _ = _checked(lambda: self._location(latest))
        _agreement((str(latest), backend, keep_last))

        def prune():
            """Retain the source ``Checkpoints.prune_resume.prune`` implementation with documented adaptations.

            Provenance:
                Extracted from archived NOE source::Checkpoints.prune_resume.prune; see module
                provenance (F061).
            """
            if rank != 0:
                return
            if type(keep_last) is not int or keep_last < 2:
                raise ValueError("Keep at least two full-state checkpoints")
            root = latest.parent
            if root.name != "resume_checkpoints" or root.resolve(strict=True) != root:
                raise ValueError(
                    "Refusing to prune outside the rolling checkpoint directory"
                )
            update = self.inspect(latest, backend=backend)
            if latest.name != f"step_{update:08d}":
                raise ValueError("Latest checkpoint name differs from its contract")
            completed = []
            for path in root.iterdir():
                if (
                    not re.fullmatch(r"step_[0-9]{8,}", path.name)
                    or path.is_symlink()
                    or not path.is_dir()
                ):
                    continue
                step = int(path.name.removeprefix("step_"))
                if step >= update or path.name != f"step_{step:08d}":
                    continue
                try:
                    if self.inspect(path, backend=backend) == step:
                        completed.append((step, path))
                except (OSError, ValueError, KeyError, TypeError):
                    continue  # Incomplete or foreign checkpoint; leave it alone.
            for _, path in sorted(completed, reverse=True)[keep_last - 1 :]:
                if path.parent != root or path.resolve(strict=True) != path:
                    raise ValueError("Refusing to prune an unexpected checkpoint path")
                shutil.rmtree(path)
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

        _checked(prune)

    def _manifest(self, path, backend, *, inventory):
        """Retain the source ``Checkpoints._manifest`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Checkpoints._manifest; see module provenance
            (F061).
        """
        _regular_size(path / "READY")
        raw = (path / "READY").read_bytes()
        manifest = json.loads(raw)
        contract = self._contract(backend, manifest["contract"]["update"])
        if raw != canonical_bytes(manifest) or manifest["contract"] != contract:
            raise ValueError(
                "Checkpoint contract differs from the active recipe or topology"
            )
        if inventory and manifest["files"] != _inventory(
            path, backend, self.plan.world_size
        ):
            raise ValueError("Native checkpoint inventory does not match READY")
        return manifest

    def inspect(self, path, *, backend):
        """Check a source checkpoint before model allocation, without loading tensors.

        Provenance:
            Extracted from archived NOE source::Checkpoints.inspect; see module provenance (F061).
        """
        path = Path(path)
        if path.is_symlink():
            raise ValueError("Checkpoint path must not be a symlink")
        return self._manifest(path, backend, inventory=True)["contract"]["update"]

    def restore(self, path, engine):
        """Retain the source ``Checkpoints.restore`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Checkpoints.restore; see module provenance (F061).
        """
        path, rank, _ = _checked(lambda: self._location(path))
        _agreement(str(path))
        _checked(lambda: _validate_engine(engine, self.plan, self.recipe, 0))

        def preflight():
            """Retain the source ``Checkpoints.restore.preflight`` implementation with documented adaptations.

            Provenance:
                Extracted from archived NOE source::Checkpoints.restore.preflight; see module
                provenance (F061).
            """
            manifest = self._manifest(path, _backend(engine), inventory=rank == 0)
            contract = manifest["contract"]
            rng_file = path / _rng_name(rank)
            _regular_size(rng_file)
            if sha256_file(rng_file) != manifest["rng_sha256"][rng_file.name]:
                raise ValueError("Rank RNG checksum does not match READY")
            rng = torch.load(rng_file, map_location="cpu", weights_only=True)
            if (rng["torch_cuda"] is not None) != (engine.device.type == "cuda"):
                raise ValueError(
                    "Checkpoint RNG device type differs from the active engine"
                )
            return contract, rng

        contract, rng = _checked(preflight)
        _agreement(contract)
        update = contract["update"]
        if isinstance(engine, Zero2Engine):
            loaded, client = engine.model.load_checkpoint(
                str(path),
                tag=_NATIVE,
                load_module_strict=True,
                load_optimizer_states=True,
                load_lr_scheduler_states=False,
                load_module_only=False,
            )

            def verify_native():
                """Retain the source ``Checkpoints.restore.verify_native`` implementation with documented adaptations.

                Provenance:
                    Extracted from archived NOE source::Checkpoints.restore.verify_native; see module
                    provenance (F061).
                """
                if not loaded or client.get(_CLIENT_KEY) != contract:
                    raise ValueError(
                        "DeepSpeed did not restore the expected native checkpoint"
                    )
                _validate_engine(engine, self.plan, self.recipe, update)

            _checked(verify_native)
        else:

            def restore_torch():
                """Retain the source ``Checkpoints.restore.restore_torch`` implementation with documented adaptations.

                Provenance:
                    Extracted from archived NOE source::Checkpoints.restore.restore_torch; see module
                    provenance (F061).
                """
                state = torch.load(
                    path / "model.pt", map_location="cpu", weights_only=True
                )
                if state[_CLIENT_KEY] != contract:
                    raise ValueError("Torch payload does not match the READY contract")
                _model(engine).load_state_dict(state["model"], strict=True)
                engine.optimizer.load_state_dict(state["optimizer"])
                engine.completed_updates = update
                _validate_engine(engine, self.plan, self.recipe, update)

            _checked(restore_torch)
        _checked(lambda: _restore_rng(rng, engine.device))
        return update

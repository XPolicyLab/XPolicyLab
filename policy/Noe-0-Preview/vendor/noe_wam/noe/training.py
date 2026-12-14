"""Optimizer-update loop shared by local tests and the ZeRO-2 recipe.

Provenance:
    Internal source: archived NOE extraction (F081).
    Source SHA256: 9a98db9c1e8fb3867537d2159976ca8ddbc3c24d3a72d438416b51e5032e7a62.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE extracts and narrows the frozen implementation; see the per-symbol mapping for retained and adapted code.
    Audit record: F081 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from contextlib import nullcontext

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .optimization import OptimizerRecipe
from .runtime import install_zero2_stream_lifetime
from .sampling import GlobalBatchPlan


class TorchEngine:
    """Unsharded reference execution (including CPU DDP).

    Provenance:
        Extracted from archived NOE source::TorchEngine; see module provenance (F081).
    """

    def __init__(self, model, optimizer, *, device):
        """Retain the source ``TorchEngine.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::TorchEngine.__init__; see module provenance (F081).
        """
        self.device, self.optimizer = torch.device(device), optimizer
        self.model = model
        self.completed_updates = 0
        if dist.is_initialized() and dist.get_world_size() > 1:
            ids = [self.device.index] if self.device.type == "cuda" else None
            self.model = DistributedDataParallel(model, device_ids=ids)

    def begin(self, lr):
        """Retain the source ``TorchEngine.begin`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::TorchEngine.begin; see module provenance (F081).
        """
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)

    def scope(self, boundary):
        """Retain the source ``TorchEngine.scope`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::TorchEngine.scope; see module provenance (F081).
        """
        if isinstance(self.model, DistributedDataParallel) and not boundary:
            return self.model.no_sync()
        return nullcontext()

    def backward(self, loss, accumulation):
        """Retain the source ``TorchEngine.backward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::TorchEngine.backward; see module provenance (F081).
        """
        (loss / accumulation).backward()

    def step(self, boundary, recipe):
        """Retain the source ``TorchEngine.step`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::TorchEngine.step; see module provenance (F081).
        """
        if not boundary:
            return None
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            recipe.clip_grad,
            error_if_nonfinite=True,
        )
        self.optimizer.step()
        self.completed_updates += 1
        return norm


def zero_config(
    plan: GlobalBatchPlan, recipe: OptimizerRecipe, *, stage, overlap_comm=False
):
    """Retain the source ``zero_config`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::zero_config; see module provenance (F081).
    """
    if type(overlap_comm) is not bool:
        raise ValueError("ZeRO-2 overlap_comm must be boolean")
    if stage not in (1, 2):
        raise ValueError("NOE WAM supports ZeRO stage 1 or 2")
    bucket = 200_000_000 if stage == 1 else 20_000_000
    config = {
        "train_batch_size": plan.global_batch,
        "train_micro_batch_size_per_gpu": plan.microbatch,
        "gradient_accumulation_steps": plan.accumulation,
        "gradient_clipping": recipe.clip_grad,
        "bf16": {"enabled": True},
        "zero_optimization": {
            "stage": stage,
            "contiguous_gradients": True,
            "overlap_comm": overlap_comm,
            "reduce_bucket_size": bucket,
            "allgather_bucket_size": bucket,
        },
    }
    if stage == 2:
        config["zero_optimization"]["reduce_scatter"] = True
    return config


def zero2_config(plan: GlobalBatchPlan, recipe: OptimizerRecipe, *, overlap_comm=False):
    """Retain the source ``zero2_config`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::zero2_config; see module provenance (F081).
    """
    return zero_config(plan, recipe, stage=2, overlap_comm=overlap_comm)


class Zero2Engine:
    """Native DeepSpeed accumulation, clipping and FP32 optimizer masters.

    Provenance:
        Extracted from archived NOE source::Zero2Engine; see module provenance (F081).
    """

    @classmethod
    def create(cls, model, plan, recipe, *, device, overlap_comm=False):
        """Retain the source ``Zero2Engine.create`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Zero2Engine.create; see module provenance (F081).
        """
        import deepspeed

        device = torch.device(device)
        if (
            device.type != "cuda"
            or not dist.is_initialized()
            or dist.get_world_size() != plan.world_size
        ):
            raise ValueError(
                "ZeRO-2 requires an initialized matching CUDA process group"
            )
        optimizer = recipe.make_adamw(model, fused=True)
        engine, _, _, _ = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            config=zero2_config(plan, recipe, overlap_comm=overlap_comm),
            dist_init_required=False,
        )
        install_zero2_stream_lifetime(engine.optimizer)
        return cls(engine, device)

    def __init__(self, engine, device):
        """Retain the source ``Zero2Engine.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Zero2Engine.__init__; see module provenance (F081).
        """
        self.model, self.device = engine, device
        self.optimizer = engine.optimizer

    @property
    def completed_updates(self):
        """Retain the source ``Zero2Engine.completed_updates`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Zero2Engine.completed_updates; see module
            provenance (F081).
        """
        return self.model.global_steps

    def begin(self, lr):
        """Retain the source ``Zero2Engine.begin`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Zero2Engine.begin; see module provenance (F081).
        """
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def scope(self, boundary):
        """Retain the source ``Zero2Engine.scope`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Zero2Engine.scope; see module provenance (F081).
        """
        if self.model.is_gradient_accumulation_boundary() != boundary:
            raise RuntimeError("ZeRO accumulation cursor differs from the global plan")
        return nullcontext()

    def backward(self, loss, accumulation):
        """Retain the source ``Zero2Engine.backward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Zero2Engine.backward; see module provenance (F081).
        """
        del accumulation
        # The engine scales by its configured accumulation count.
        self.model.backward(loss)

    def step(self, boundary, recipe):
        """Retain the source ``Zero2Engine.step`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Zero2Engine.step; see module provenance (F081).
        """
        del recipe
        # Native BF16 ZeRO-2 does not run its FP16 overflow check. Its norm
        # reporting also maps NaN/Inf to -1 before taking the global L2 norm,
        # which can turn an invalid gradient group into a finite reported 1.
        # Check the reduced partitions collectively before Adam can mutate them.
        if boundary and self.optimizer.has_overflow(partition_gradients=True):
            raise FloatingPointError("Nonfinite ZeRO-2 reduced gradients before update")
        before, skipped = self.model.global_steps, self.model.skipped_steps
        self.model.step()
        if (
            self.model.skipped_steps != skipped
            or self.model.global_steps != before + int(boundary)
        ):
            raise FloatingPointError(
                "ZeRO-2 optimizer update did not match the planned boundary"
            )
        if boundary:
            norm = self.model.get_global_grad_norm()
            if norm is None:
                raise FloatingPointError("Missing ZeRO-2 gradient norm")
            return norm
        return None


def _assert_finite_on_all_ranks(scalar, message):
    """Retain the source ``_assert_finite_on_all_ranks`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_assert_finite_on_all_ranks; see module provenance
        (F081).
    """
    flag = torch.isfinite(scalar).all().to(torch.int32)
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    if flag.item() != 1:
        raise FloatingPointError(message)

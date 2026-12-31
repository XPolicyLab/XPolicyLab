"""One shuffled window population shared by all data-parallel ranks.

Provenance:
    Internal source: archived NOE extraction (F078).
    Source SHA256: 67bfe4e243629ee6a08fce6e193f164a79791d40c285551bb63da06f4883a332.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F078 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from torch.utils.data import ConcatDataset, Dataset


def window_pool(
    sources: Mapping[str, Dataset], *, activated_reserved: frozenset[str] = frozenset()
) -> ConcatDataset:
    """Concatenate admitted windows in stable source order, without reweighting.

    Source admission belongs to the publication, not a dataset-name allowlist.
    ``activated_reserved`` is accepted only to read historical publications;
    it no longer controls membership.

    Provenance:
        Extracted from archived NOE source::window_pool; see module provenance (F078).
    """
    if not sources:
        raise ValueError("No admitted open-data windows")
    del activated_reserved
    ordered = [sources[name] for name in sorted(sources)]
    if any(len(source) == 0 for source in ordered):
        raise ValueError("Active sources must have admitted windows")
    return ConcatDataset(ordered)


def natural_epoch_sampler(
    pool: ConcatDataset, *, seed: int, microbatch: int, world_size: int
):
    """Use the native global permutation; the distributed loader shards it once.

    Provenance:
        Extracted from archived NOE source::natural_epoch_sampler; see module provenance
        (F078).
    """
    from noe_wam.training.train_wam import ResumableEpochSampler

    if microbatch < 1 or world_size < 1:
        raise ValueError("microbatch and world_size must be positive")
    return ResumableEpochSampler(
        pool, seed=seed, batch_size=microbatch, num_processes=world_size
    )


@dataclass(frozen=True)
class GlobalBatchPlan:
    """One permutation per epoch, with a cursor in completed optimizer updates.

    Provenance:
        Extracted from archived NOE source::GlobalBatchPlan; see module provenance (F078).
    """

    population: int
    seed: int
    world_size: int
    microbatch: int
    accumulation: int

    def __post_init__(self):
        """Retain the source ``GlobalBatchPlan.__post_init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::GlobalBatchPlan.__post_init__; see module
            provenance (F078).
        """
        if any(type(v) is not int for v in vars(self).values()):
            raise ValueError("Batch plan requires integer sizes and seed")
        if (
            min(self.world_size, self.microbatch, self.accumulation) < 1
            or self.population < self.global_batch
        ):
            raise ValueError("Need one complete effective batch and positive topology")

    @property
    def local_batch(self):
        """Retain the source ``GlobalBatchPlan.local_batch`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::GlobalBatchPlan.local_batch; see module provenance
            (F078).
        """
        return self.microbatch * self.accumulation

    @property
    def global_batch(self):
        """Retain the source ``GlobalBatchPlan.global_batch`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::GlobalBatchPlan.global_batch; see module provenance
            (F078).
        """
        return self.world_size * self.local_batch

    @property
    def updates_per_epoch(self):
        """Retain the source ``GlobalBatchPlan.updates_per_epoch`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::GlobalBatchPlan.updates_per_epoch; see module
            provenance (F078).
        """
        return self.population // self.global_batch

    def rank_batches(self, rank, *, start_update, updates):
        """Retain the source ``GlobalBatchPlan.rank_batches`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::GlobalBatchPlan.rank_batches; see module provenance
            (F078).
        """
        return _RankBatches(self, rank, start_update=start_update, updates=updates)


class _RankBatches:
    """Retain the source ``_RankBatches`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_RankBatches; see module provenance (F078).
    """

    def __init__(self, plan, rank, *, start_update, updates):
        """Retain the source ``_RankBatches.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_RankBatches.__init__; see module provenance
            (F078).
        """
        if not 0 <= rank < plan.world_size or start_update < 0 or updates < 1:
            raise ValueError("Invalid rank or optimizer update range")
        self.plan, self.rank, self.start, self.updates = (
            plan,
            rank,
            start_update,
            updates,
        )

    def __len__(self):
        """Retain the source ``_RankBatches.__len__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_RankBatches.__len__; see module provenance (F078).
        """
        return self.updates * self.plan.accumulation

    def __iter__(self):
        """Retain the source ``_RankBatches.__iter__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_RankBatches.__iter__; see module provenance
            (F078).
        """
        from noe_wam.training.train_wam import ResumableEpochSampler

        p = self.plan
        previous_epoch = None
        for cursor in range(self.start, self.start + self.updates):
            epoch, offset = divmod(cursor, p.updates_per_epoch)
            if epoch != previous_epoch:
                permute = ResumableEpochSampler._permutation(
                    p.population, p.seed + epoch
                )
                previous_epoch = epoch
            start = offset * p.global_batch + self.rank * p.local_batch
            for m in range(p.accumulation):
                low = start + m * p.microbatch
                yield [permute(pos) for pos in range(low, low + p.microbatch)]

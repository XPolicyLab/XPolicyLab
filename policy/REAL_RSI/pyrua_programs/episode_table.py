"""Bind an observation-derived horizontal support plane for a task-dedicated PyRUA server."""
from contextlib import contextmanager
from functools import partial
import json
import math

from .swap_motion import measured_motion


@contextmanager
def episode_table(state, table_z, source, out):
    from pyrualean.hosts import robodojo_sight as sight

    if not math.isfinite(table_z) or not source:
        raise ValueError("a finite measured plane and its source are required")
    with measured_motion(state, table_z) as bases:
        seeds, measure = sight.seeds, sight.measure
        try:
            sight.seeds = partial(seeds, base_z=table_z)
            sight.measure = partial(measure, base_z=table_z)
            out.mkdir(parents=True, exist_ok=True)
            (out / 'table_calibration.json').write_text(json.dumps({
                'table_z_m': table_z, 'source': source, 'bases_from_public_state': bases,
                'clearance_plane': 'unbounded',
            }, indent=2))
            yield bases
        finally:
            sight.seeds, sight.measure = seeds, measure

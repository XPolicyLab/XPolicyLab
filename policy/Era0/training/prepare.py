"""Validate an existing LeRobot v3 EE export."""
import json
from pathlib import Path
import pyarrow.parquet as pq

def inspect(root):
    root = Path(root).expanduser().resolve(strict=True)
    info = json.loads((root/'meta/info.json').read_text())
    if not str(info['codebase_version']).startswith('v3'):
        raise ValueError('Expected LeRobot v3, not raw HDF5 or joint-only data')
    tables = sorted((root/'meta/episodes').rglob('*.parquet'))
    if not tables: raise ValueError('Missing v3 episode metadata')
    episodes = [r for p in tables for r in pq.read_table(p).to_pylist()]
    data_files = sorted((root/'data').rglob('*.parquet'))
    if not data_files: raise ValueError('Missing data Parquet')
    columns = pq.read_schema(data_files[0]).names
    required = ['observation.ee_state_left', 'observation.ee_state_right',
                'action_ee10_left', 'action_ee10_right']
    if not all(k in columns for k in required):
        raise ValueError(f'Expected EE10 export columns {required}; got {columns}')
    return dict(root=str(root), episodes=len(episodes), frames=sum(int(r['length']) for r in episodes),
                codebase_version=info['codebase_version'])


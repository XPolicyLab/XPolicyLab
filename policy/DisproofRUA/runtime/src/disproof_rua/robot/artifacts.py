"""Carry public operation data between Python scripts in the same session."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any
import warnings

from disproof_rua.types import Pose, Result
from disproof_rua.utils import public_value


FORMAT = 'disproof_rua.operation-data.v1'


def _session_context() -> dict:
    # The client assembles Robot classes, so resolve transport at this I/O boundary.
    from disproof_rua.client import request
    socket = os.environ.get('DISPROOF_RUA_SOCKET')
    if not socket:
        raise RuntimeError('Saved operation data requires an active Disproof RUA session')
    state = request(Path(socket), 'state')
    return {'session': socket, 'controls': state['actions']}


def _record_use(path: Path, operation: str, **details) -> None:
    try:
        with path.with_suffix(path.suffix + '.artifact-usage.jsonl').open('a') as stream:
            stream.write(json.dumps({'operation': operation, 'time': time.time(), **details}) + '\n')
    except OSError:
        pass  # Audit failure must not replace measured action feedback.


def save_artifact(path: str | Path, value: Any, *, kind: str = 'operation_data') -> str:
    """Save public Objects, Regions, Poses or candidate dictionaries without overwriting.

    This preserves SDK types and values, not a live observation or a guarantee of
    reachability. Keep images in snapshots; save the compact operation inputs.
    """
    from disproof_rua.client import encode
    destination = Path(path).resolve()
    if destination.exists():
        raise FileExistsError(f'Choose a new artifact path: {destination}')
    context = _session_context()
    document = {'format': FORMAT, 'kind': kind, 'context': context, 'value': encode(value)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=destination.parent,
                                         delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(document, stream, ensure_ascii=False, allow_nan=False, default=public_value)
            stream.write('\n')
        os.link(temporary, destination)  # Publish atomically; never replace an older batch.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    _record_use(destination, 'save', kind=kind, controls=context['controls'])
    return str(destination)


def _load_artifact(path: str | Path) -> tuple[Any, dict, dict]:
    from disproof_rua.client import decode
    source = Path(path).resolve()
    document = json.loads(source.read_text())
    if document.get('format') != FORMAT:
        raise ValueError('Unsupported operation artifact format')
    context = _session_context()
    saved = document['context']
    if saved['session'] != context['session']:
        raise ValueError('Operation artifact belongs to another session')
    changed = saved['controls'] != context['controls']
    value = decode(document['value'])
    _record_use(source, 'load', kind=document['kind'], context_changed=changed)
    return value, saved, context


def load_artifact(path: str | Path) -> Any:
    """Restore public values without recapturing, regenerating or moving.

    Read-only calls do not invalidate records. A later physical control command
    may have changed state, even if it failed; no new observation is requested.
    An unchanged control count does not prove that a dynamic scene stayed fixed.
    """
    value, saved, context = _load_artifact(path)
    if saved['controls'] != context['controls']:
        warnings.warn('A physical control command was issued after this record; state may differ. '
                      'Assess relevance using returned measurements and available observations.',
                      UserWarning, stacklevel=2)
    return value


def _candidate_history(path: Path, context: dict) -> dict[str, str]:
    """Keep full receipts on disk; expose only the latest check and execution."""
    latest, counts = {}, {}
    receipt = path.with_suffix(path.suffix + '.artifact-usage.jsonl')
    if not receipt.exists():
        return {}
    with receipt.open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get('operation') not in {'check', 'execute'} or not event.get('candidate_id'):
                continue
            key = (event['candidate_id'], event['operation'])
            group = (*key, event.get('query'), event.get('controls'), event.get('status'), event.get('detail'))
            counts[group] = counts.get(group, 0) + 1
            latest[key] = (event, counts[group])
    summaries = {}
    for candidate_id in {key[0] for key in latest}:
        lines = []
        for operation, label in [('check', 'Last check'), ('execute', 'Last execution')]:
            item = latest.get((candidate_id, operation))
            if item is None:
                continue
            event, count = item
            detail = f"; {event['detail']}" if event.get('detail') else ''
            query = f" [request {event['query'][:8]}]" if event.get('query') else ''
            if event.get('controls') is None:
                relevance = '; control context unavailable'
            elif event['controls'] != context['controls']:
                relevance = '; later physical control issued'
            else:
                relevance = ''
            lines.append(f"{label}{query}: {event.get('status', 'unknown')}{detail}; "
                         f"same-context count={count}{relevance}.")
        summaries[candidate_id] = '\n'.join(lines)
    return summaries


def load_grasp_candidates(path: str | Path) -> list[dict]:
    """Load a batch once for comparison, with compact advisory history per ID.

    History never vetoes a candidate, runs another check or requests an image.
    Print only the records needed for the current decision; full receipts stay
    beside the saved batch. Changes in control count only indicate possible
    state changes, not confirmed motion or invalid geometry.
    """
    source = Path(path).resolve()
    options, saved, context = _load_artifact(source)
    if not isinstance(options, dict) or not isinstance(options.get('candidates'), list):
        raise ValueError('Artifact does not contain grasp candidates')
    history = _candidate_history(source, context)
    candidates = options['candidates']
    ids = [item.get('candidate_id') for item in candidates]
    if any(not isinstance(name, str) for name in ids) or len(set(ids)) != len(ids):
        raise ValueError('Saved candidates require distinct candidate_id values')
    for candidate in candidates:
        if not all(isinstance(candidate.get(key), Pose) for key in ('target', 'pregrasp')):
            raise ValueError('Saved candidate needs pregrasp and target Poses')
        candidate_id = candidate['candidate_id']
        candidate['saved_from'] = {'path': str(source), 'candidate_id': candidate_id}
        summary = history.get(candidate_id, 'No recorded checks or executions.')
        if saved['controls'] != context['controls']:
            summary += '\nPhysical control issued since batch preparation; state may differ.'
        candidate['history'] = summary
    return candidates


def load_grasp_candidate(path: str | Path, candidate_id: str) -> dict:
    """Load one fixed ID from a saved batch, preserving its original grasp poses."""
    matches = [item for item in load_grasp_candidates(path) if item['candidate_id'] == candidate_id]
    if len(matches) != 1:
        raise ValueError(f'Expected one saved candidate named {candidate_id}')
    candidate = matches[0]
    _record_use(Path(path).resolve(), 'select', candidate_id=candidate_id)
    return candidate


def record_candidate_result(candidate: dict | None, operation: str, result: Result | dict,
                            *, inputs: dict) -> None:
    """Associate an explicit candidate with a real result; never change execution.

    Request parameters distinguish paths, openings and observation samples.
    Recording is best effort: an audit failure must not replace physical feedback.
    """
    if candidate is None:
        return
    origin = candidate.get('saved_from')
    if not isinstance(origin, dict) or not origin.get('path'):
        return
    try:
        request = public_value(inputs)
        query = hashlib.sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if isinstance(result, Result):
            status, detail = result.status, result.message
        else:
            status = result.get('status', 'unknown')
            detail = result.get('reason') or result.get('message', '')
            if not detail:
                detail = next((stage['reason'] for stage in result.get('stages', []) if stage.get('reason')), '')
            if not detail and status == 'caution':
                detail = 'Sampled joint route has a collision warning'
        try:
            controls = _session_context()['controls']
        except (OSError, RuntimeError, ValueError, KeyError):
            controls = None
        _record_use(Path(origin['path']), operation, candidate_id=origin.get('candidate_id'),
                    status=status, detail=' '.join(str(detail).split())[:96],
                    controls=controls, query=query, request=request)
    except (OSError, RuntimeError, ValueError, TypeError):
        pass

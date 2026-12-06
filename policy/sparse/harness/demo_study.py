"""Live demo study: at the start of an episode, one isolated model call studies the official demonstrations of the
current task and writes an episode demo summary. The summary is added to the first planning observation (the first
round stays in context for the whole episode) and saved in the sandbox. Nothing is reused across episodes.

Enabled by config {"demo_study": {"enabled": true, "detail": 5, "python": <env with pandas>}}.
A failed study call is repeated within the same episode, at most "retries" more times (default 2).
"""
from __future__ import annotations
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..runtime.io_utils import atomic
from .api import APIError, image_content, text_content

POLICY = Path(__file__).resolve().parents[1]
SKILL = (POLICY / "assets/prompts/demo_study_skill.md").read_text()
SKILL_STUDY, SKILL_EXEC = SKILL.split("## 6. General rules for execution", 1)

PLANNER_NOTE = """
## Episode demonstrations

At the start of each episode, a separate call studies the official demonstrations of the current task
(statistics over all of them and several in detail) and writes an episode demo summary. It is included in the
first observation message and saved as `/work/episode_notes.md`; the material is in `/work/demo_study/`
(`stats.md`, `all_demos.csv`, `demo_<id>.md`, and contact sheets `demo_<id>_head.jpg` / `demo_<id>_wrist.jpg`
that view_image can open). The summary applies to this episode only. It describes how demonstrators did the
task; measure the current scene and plan your own targets rather than copying demonstration poses.
No task spec or task methods are installed: give task.measure_parts prompts or {name, prompt} dicts directly.

## General rules for execution
""" + SKILL_EXEC

STUDY_SYSTEM = """You prepare an operation summary for one robot manipulation episode that is about to start.

Robot: two ARX X5 arms with parallel grippers at a table (left arm base at x < 0, right arm base at x > 0); world
frame in metres, z up; control at 25 Hz, so one demonstration frame equals one control step. A separate planner will
control the robot during this episode: it sees the cameras, measures the scene with tools, and commands gripper
poses by three points (two jaw points and a point on the approach axis) plus gripper open/close commands.

You receive the official task instruction, the current head-camera image, statistics computed over all official
demonstrations of this task, and several demonstrations in detail (the first ones from layouts whose head-camera first
frame is most similar to the current one, the others from different layouts): an event table (grasp point, approach
axis "tool" and opening axis "jaw" where each gripper event starts), a phase table and two contact sheets each.
@@CODE_NOTE@@

""" + SKILL_STUDY + """
Keep the summary under about 2000 words. Submit it with submit_episode_demo_summary."""

NO_CODE = 'You have no code tool in this call; state what the planner should verify with run_python on the tables.'
WITH_CODE = ('You have run_python in this call: persistent Python with numpy, no network. The material is in '
             '/work/demo_study/ (stats.md, all_demos.csv, demo_<id>.md, and trajectories.npz with every step of every '
             'demonstration). Use it for every amount the summary needs that the tables do not give, including amounts '
             'inside a stage that has no gripper event, and write the computed numbers into the summary. Do not leave a '
             'computation on demonstration data to the planner. You have at most {n} code calls; each runs up to 45 s '
             'and returns what it prints.')
CODE_TOOL = {'name': 'run_python',
             'description': 'Run Python on the demonstration material in /work/demo_study/. Use print() for values.',
             'schema': {'type': 'object', 'additionalProperties': False, 'required': ['code'],
                        'properties': {'code': {'type': 'string'}}}}

STUDY_TOOLS = [{'name': 'submit_episode_demo_summary',
                'description': 'Submit the episode demo summary (plain text or Markdown).',
                'schema': {'type': 'object', 'additionalProperties': False, 'required': ['summary'],
                           'properties': {'summary': {'type': 'string', 'maxLength': 22000}}}}]

HEADER = ('## Episode demo summary\n\nWritten at the start of this episode by a separate call that studied the official '
          'demonstrations of the current task. It applies to this episode only; material in /work/demo_study/.\n\n')


def _output_text(response):
    parts = []
    for item in response.get('output', []) or []:
        if item.get('type') == 'message':
            parts += [c.get('text', '') for c in item.get('content', []) if c.get('type') in ('output_text', 'text')]
    for block in response.get('content', []) or []:
        if block.get('type') == 'text':
            parts.append(block.get('text', ''))
    return '\n'.join(p for p in parts if p).strip()


def _copy_material(out, work):
    if (out / 'material').is_dir():
        dest = work / 'demo_study'
        dest.mkdir(exist_ok=True)
        for f in (out / 'material').iterdir():
            if f.is_file():
                shutil.copy2(f, dest / f.name)


def _no_retry(exc):
    """Errors that another attempt cannot fix: the account or credential is rejected, or the API stayed unreachable
    for the whole recovery window. Those are left to the service-level handling (SPARSE_STOP_ON_API_FAILURE)."""
    if not isinstance(exc, APIError):
        return False
    return (getattr(exc, 'reason', '') == 'api_retry_window_exhausted'
            or any(code in str(exc) for code in ('HTTP 401', 'HTTP 402', 'HTTP 403', 'HTTP 429')))


def run_demo_study(agent, req):
    cfg = agent.config.get('demo_study') or {}
    out = agent.root / 'demo_study'
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    record = {'request_id': req.get('request_id'), 'observation_id': req['observation_id'], 'task': req['task'],
              'config': cfg, 'started_unix_s': t0, 'attempts': []}
    try:
        source, manifest, obs = agent._last_stage
        head = source / manifest['files']['cam_head']['name']
        cmd = [cfg.get('python') or os.environ.get('SPARSE_DEMO_PYTHON') or sys.executable, str(POLICY / 'harness/demo_material.py'),
               '--task', req['task'], '--current-head', str(head), '--out', str(out / 'material'),
               '--detail', str(int(cfg.get('detail', 5)))]
        built = subprocess.run(cmd, capture_output=True, text=True, timeout=float(cfg.get('build_timeout_s', 600)),
                               env={'SPARSE_POLICY': str(POLICY), 'PATH': '/usr/bin:/bin',
                                    **{k: os.environ[k] for k in ('SPARSE_DEMO_DATASET', 'SPARSE_FFMPEG') if os.environ.get(k)}})
        (out / 'build.log').write_text(built.stdout + '\n' + built.stderr)
        if built.returncode != 0:
            raise RuntimeError('demo material build failed: ' + built.stderr.strip()[-400:])
        material = json.loads((out / 'material' / 'material.json').read_text())
        provider = agent.api.provider
        instruction = obs.get('instruction', '')
        content = [text_content('Official task instruction: ' + (instruction if isinstance(instruction, str)
                                                                  else ' '.join(instruction)), provider)]
        for item in material['items']:
            content.append(image_content(Path(item['path']), provider) if item['type'] == 'image'
                           else text_content(item['text'], provider))
        code_left = max(0, int(cfg.get('code_calls', 0)))
        system = STUDY_SYSTEM.replace('@@CODE_NOTE@@', WITH_CODE.format(n=code_left) if code_left else NO_CODE)
        if code_left:
            _copy_material(out, agent.sandbox.work)
        attempts = 1 + max(0, int(cfg.get('retries', 2)))
        code_calls = code_left
        for attempt in range(1, attempts + 1):  # same material and prompt; nothing is reset and no control step is used
            code_left = code_calls
            try:
                messages = [{'role': 'user', 'content': content}]
                summary, code_log = '', []
                for turn in range(code_left + 3):
                    tools = STUDY_TOOLS + ([CODE_TOOL] if code_left else [])
                    response = agent.api.call(agent.api.payload(system, messages, tools),
                                              {**req, 'kind': 'demo_study', 'context_selection': {'mode': 'isolated_demo_study'}})
                    calls = agent.api.calls(response)
                    done = [c for c in calls if c['name'] == 'submit_episode_demo_summary']
                    if done or not calls:
                        summary = (done[0]['input'].get('summary') if done else '') or _output_text(response)
                        break
                    agent.api.append_response(messages, response)
                    results = []
                    for i, call in enumerate(calls):
                        if call['name'] == 'run_python' and code_left > 0:
                            code_left -= 1
                            try:
                                text = agent.sandbox.execute(call['input']['code'], out / 'code' / (f'{turn:02d}_{i}' if attempt == 1 else f'retry{attempt - 1}_{turn:02d}_{i}'),
                                                             req['deadline'] - 1)
                            except Exception as exc:
                                text = f'Tool error: {type(exc).__name__}: {exc}'
                            code_log.append({'turn': turn, 'chars': len(text)})
                            text = text[:12000] + (f'\n{code_left} code calls remain.' if code_left else
                                                   '\nNo code calls remain; submit the summary now.')
                        else:
                            text = 'No code calls remain; submit the summary now.'
                        results.append((call['id'], text))
                    agent.api.append_results(messages, results)
                if not summary.strip():
                    raise RuntimeError('the study call returned no summary')
                record['attempts'].append({'attempt': attempt, 'status': 'ok'})
                break
            except Exception as exc:
                record['attempts'].append({'attempt': attempt, 'status': 'failed',
                                           'error': f'{type(exc).__name__}: {str(exc)[:300]}'})
                if attempt == attempts or _no_retry(exc) or time.time() >= req['deadline'] - 60:
                    raise
        record['code_calls_used'] = len(code_log)
        record.update(status='ok', picks=material['meta']['picks'], build_seconds=material['meta']['seconds'])
    except Exception as exc:  # the episode continues; the archive marks it so it can be excluded
        summary = f'Episode demo study failed ({type(exc).__name__}: {str(exc)[:300]}); no demonstration summary is available.'
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    record['seconds'] = round(time.time() - t0, 1)
    (out / 'summary.md').write_text(summary)
    atomic(out / 'record.json', record)
    work = agent.sandbox.work
    _copy_material(out, work)
    (work / 'episode_notes.md').write_text(HEADER + summary + '\n')
    return HEADER + summary

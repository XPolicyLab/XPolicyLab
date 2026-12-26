"""Check the HWM0 source contract without importing its CUDA dependencies."""

import ast
from pathlib import Path
import sys


REQUIRED = {
    'deploy.py': {'eval_one_episode'},
    'hwm/processing/history.py': {'VisualMemoryBuffer', 'VisualMemoryConfig'},
    'hwm/runtime/robodojo/client.py': {'guard_enabled', 'IKGuard'},
    'hwm/runtime/robodojo/control.py': {'control_chunk', 'native_action', 'ENV_FROM_HEAD_CAMERA'},
    'hwm/runtime/robodojo/x5_control.py': {'solve_forward_x5_ik'},
}
METHODS = {'__init__', 'reset', 'update_obs', 'update_obs_batch', 'get_action', 'get_action_batch', 'infer_context'}


def check(root):
    if not root.is_dir():
        raise SystemExit('Missing policy/HWM0. Run bash setup_hwm0.sh in policy/HoloAgent_1_preview.')
    errors = []
    for filename in (*REQUIRED, 'model.py', 'server.py', 'deploy.yml', 'setup_eval_policy_server.sh'):
        path = root / filename
        if not path.is_file() or not path.stat().st_size:
            errors.append(f'{filename}: missing or empty')
            continue
        if not filename.endswith('.py'):
            continue
        try:
            tree = ast.parse(path.read_text(encoding='utf-8'), filename=filename)
        except SyntaxError as exc:
            errors.append(str(exc))
            continue
        if filename == 'model.py':
            names = {method.name for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == 'Model'
                     for method in cls.body if isinstance(method, ast.FunctionDef)}
            missing = METHODS - names
        elif filename == 'server.py':
            missing = {'infer_context'} - {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        else:
            names = {node.name for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
            names.update(alias.asname or alias.name for node in tree.body if isinstance(node, ast.ImportFrom)
                         for alias in node.names)
            names.update(target.id for node in tree.body if isinstance(node, ast.Assign)
                         for target in node.targets if isinstance(target, ast.Name))
            missing = REQUIRED[filename] - names
        if missing:
            errors.append(f'{filename}: missing {", ".join(sorted(missing))}')
    if errors:
        raise SystemExit('Incompatible HWM0 source (expected PR #286):\n' + '\n'.join(errors))
    print('HWM0 source interface check passed (no runtime or weights loaded).')


if __name__ == '__main__':
    check(Path(sys.argv[1]))

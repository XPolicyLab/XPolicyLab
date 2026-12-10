from __future__ import annotations

import math

import numpy as np
import pytest

from knowin_agent.program.sandbox import Sandbox, validate_sandbox_ast


class _Secret:
    hidden_state = "PRIVILEGED"


def _make_sandbox() -> Sandbox:
    secret = _Secret()

    def get_observation():
        return secret is not None

    return Sandbox({"get_observation": get_observation})


ESCAPES = [
    'x = getattr(get_observation, "__clo" + "sure__")[0].cell_contents.hidden_state',
    'x = get_observation.__closure__',
    'x = get_observation._private',
    'import statistics\nx = statistics.sys.modules["os"]',
    'import json\nx = json.decoder',
    'import collections\nx = collections.abc',
    'x = np.lib',
    'x = np.load',
    'x = np.loadtxt("/etc/hosts", dtype=str)',
    'x = np.ctypeslib',
    'np.zeros(2).tofile("/tmp/x")',
    'g = (i for i in range(2))\nx = g.gi_frame.f_back.f_globals',
    'x = "{0.__globals__}".format(get_observation)',
    't = "{0.x}"\nx = t.format(get_observation)',
    'x = str.format("{0}", 1)',
    'x = getattr("{0}", "format")',
    'x = __builtins__',
    'math.pi = 3.0',
    'np.linalg.norm = abs',
]


@pytest.mark.parametrize("code", ESCAPES)
def test_sandbox_blocks_escape_vectors(code: str) -> None:
    sb = _make_sandbox()
    res = sb.execute(code)
    assert res["ok"] is False, code
    assert "x" not in sb.globals or sb.globals["x"] != "PRIVILEGED"


def test_host_modules_not_mutated_by_sandbox() -> None:
    sb = _make_sandbox()
    sb.execute("math.pi = 3.0")
    sb.execute("np.linalg.norm = abs")
    assert math.pi == pytest.approx(3.141592653589793)
    assert np.linalg.norm is not abs


def test_sandbox_keeps_normal_numeric_programs_working() -> None:
    sb = _make_sandbox()
    code = (
        "import numpy as np\n"
        "from numpy import linalg\n"
        "import statistics, itertools, functools, collections, json\n"
        "a = np.array([3.0, 4.0])\n"
        "n = float(linalg.norm(a)) + float(np.linalg.norm(a))\n"
        "m = statistics.mean([1, 2, 3])\n"
        "p = list(itertools.product([0, 1], repeat=2))\n"
        "s = functools.reduce(lambda u, v: u + v, [1, 2, 3])\n"
        "c = collections.Counter('aab')['a']\n"
        "j = json.loads(json.dumps({'k': 1}))['k']\n"
        "r = np.random.default_rng(0).uniform()\n"
        "h = hasattr(a, 'shape') and getattr(a, 'ndim') == 1\n"
        "txt = '{:.2f} {}'.format(n, m) + f'{a.shape}'\n"
        "ok = isinstance(a, np.ndarray) and math.isclose(n, 10.0)\n"
        "print(txt, ok, p, s, c, j, h, 0.0 <= r < 1.0)\n"
    )
    res = sb.execute(code)
    assert res["ok"], res["error"]
    assert res["stdout"].startswith("10.00 2(2,) True")


def test_validate_rejects_private_attribute_in_skill_code() -> None:
    with pytest.raises(ValueError):
        validate_sandbox_ast("def f(x):\n    return x._backend\n")

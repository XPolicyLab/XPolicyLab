"""Generic typed asynchronous directed StateGraph orchestration engine."""

from __future__ import annotations

import inspect
import time
from typing import Awaitable, Callable, Dict, Generic, List, Optional, TypeVar, Union

S = TypeVar("S")
NodeFn = Callable[[S], Union[S, Awaitable[S]]]
RouterFn = Callable[[S], str]
AuditHook = Callable[[str, float, S], None]

END = "__END__"


class StateGraph(Generic[S]):
    """Lightweight deterministic directed state graph supporting sync & async nodes."""

    def __init__(self) -> None:
        self._nodes: Dict[str, NodeFn[S]] = {}
        self._edges: Dict[str, str] = {}
        self._cond_edges: Dict[str, tuple[RouterFn[S], Dict[str, str]]] = {}
        self._entry: Optional[str] = None

    def add_node(self, name: str, fn: NodeFn[S]) -> "StateGraph[S]":
        self._nodes[name] = fn
        return self

    def set_entry_point(self, name: str) -> "StateGraph[S]":
        if name not in self._nodes:
            raise ValueError(f"Entry point '{name}' is not a registered node.")
        self._entry = name
        return self

    def add_edge(self, src: str, dst: str) -> "StateGraph[S]":
        self._edges[src] = dst
        return self

    def add_conditional_edges(
        self, src: str, router: RouterFn[S], path_map: Dict[str, str]
    ) -> "StateGraph[S]":
        self._cond_edges[src] = (router, dict(path_map))
        return self

    async def run(
        self,
        initial_state: S,
        max_steps: int = 40,
        audit_hook: Optional[AuditHook[S]] = None,
    ) -> S:
        if self._entry is None:
            raise RuntimeError("StateGraph has no entry point configured.")

        state = initial_state
        current = self._entry
        visited: List[str] = []

        for _ in range(max_steps):
            if current == END:
                return state
            if current not in self._nodes:
                raise KeyError(f"Unknown StateGraph node: '{current}'")

            t0 = time.perf_counter()
            fn = self._nodes[current]
            res = fn(state)
            state = await res if inspect.isawaitable(res) else res
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            visited.append(current)

            if audit_hook is not None:
                audit_hook(current, elapsed_ms, state)

            if current in self._cond_edges:
                router, mapping = self._cond_edges[current]
                route_key = router(state)
                if route_key not in mapping:
                    raise KeyError(f"Router for '{current}' returned unmapped key '{route_key}'")
                current = mapping[route_key]
            elif current in self._edges:
                current = self._edges[current]
            else:
                current = END

        raise RuntimeError(f"StateGraph exceeded max_steps={max_steps}. Trace: {visited}")

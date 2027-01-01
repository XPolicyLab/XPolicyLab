"""The table of native calls.  An entry carries the call's name (what the cell's record and the messages say), whether the
perception must hear what the hands did during it, and the function that carries it out.  The robot never holds an entry: it
gets one host-side function per call (``bound``), and a cell can hand such a function its arguments only."""

from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass
from typing import Callable

from . import arm_control, readings, scene_memory, sight_service


@dataclass(frozen=True)
class NativeCall:
    label: str
    work: Callable  #: work(software, *args, **kwargs)
    moves: bool = False  #: it may close a hand on something or open one


MOVE = NativeCall("move", arm_control.move, moves=True)
SET_GRIPPER = NativeCall("set_gripper", arm_control.set_gripper, moves=True)
GO_HOME = NativeCall("go_home", arm_control.go_home, moves=True)
HOLD_STILL = NativeCall("hold_still", arm_control.hold_still, moves=True)
OUTLINE = NativeCall("outline", sight_service.outline)
LOCATE = NativeCall("locate", sight_service.locate)
PIXEL_TO_POINT = NativeCall("pixel_to_point", sight_service.pixel_to_point)
POINT_TO_PIXEL = NativeCall("point_to_pixel", sight_service.point_to_pixel)
JOB = NativeCall("job", readings.job)
STATUS = NativeCall("status", readings.status)
FRAME = NativeCall("frame", sight_service.frame)
VIEW = NativeCall("view", sight_service.view)
CAMERA_INFO = NativeCall("camera_info", sight_service.camera_info)
KNOWN_OBJECTS = NativeCall("known_objects", scene_memory.known_objects)

TABLE = (MOVE, SET_GRIPPER, GO_HOME, HOLD_STILL, OUTLINE, LOCATE, PIXEL_TO_POINT, POINT_TO_PIXEL, JOB, STATUS, FRAME, VIEW, CAMERA_INFO,
         KNOWN_OBJECTS)
NATIVE_CALLS = tuple(call.label for call in TABLE)  #: their names; the prompt counts them
MOTION_CALLS = tuple(call.label for call in TABLE if call.moves)


def bound(answer: Callable) -> dict[str, Callable]:
    """label -> the robot's entry point for that call: a function that keeps its entry of TABLE to itself and hands it, with the
    arguments it was given, to ``answer(call, args, kwargs)`` (the cell runner, or a test's stand-in)."""
    def entry(call: NativeCall) -> Callable:
        return lambda *args, **kwargs: answer(call, args, kwargs)
    return {call.label: entry(call) for call in TABLE}


def _declared(self):
    return locals()


_DECLARATION = _declared.__code__  #: the code every declaration bound by sends must have


def sends(call: NativeCall):
    """Make a robot method the cell's side of ``call``.  The method only declares the parameters; its body is
    ``return locals()``, so Python itself binds what the cell passed (defaults filled in, a wrong argument refused with
    the usual TypeError) and hands the bound values back.  Ordinary parameters then travel positionally and keyword-only
    ones by keyword, both in the order declared, which is the form the cell's call record shows.  A declaration with
    *args or **kwargs, or with any other body, is refused when the class is defined."""
    def bind(declared):
        code = declared.__code__
        if code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS):
            raise TypeError(f"{declared.__qualname__}: a native call is declared without *args or **kwargs")
        if (code.co_code, code.co_names, code.co_nlocals) != (_DECLARATION.co_code, _DECLARATION.co_names,
                                                          code.co_argcount + code.co_kwonlyargcount):
            raise TypeError(f"{declared.__qualname__}: the body of a native call's declaration is 'return locals()' alone")
        by_place = code.co_varnames[1:code.co_argcount]
        by_keyword = code.co_varnames[code.co_argcount:code.co_argcount + code.co_kwonlyargcount]
        label = call.label

        @functools.wraps(declared)
        def request(self, *args, **kwargs):
            given = declared(self, *args, **kwargs)
            return self._send[label](*(given[name] for name in by_place), **{name: given[name] for name in by_keyword})
        return request
    return bind

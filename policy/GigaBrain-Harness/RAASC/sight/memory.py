"""Measured objects as remembered, also while a hand carries them."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..calls.sight_reports import Located
from ..core import spec
from ..core.scene_facts import SIDES

CARRY_M = spec.CARRY_REACH_M  #: a close catches an object within the pads' reach and the fingertips (0.015 m) of its extent


@dataclass
class Remembered:
    located: Located
    text: str | None  #: words that find it
    solid: np.ndarray  #: corners of its bounding solid
    bottom: float
    height: float | None  #: as measured in two or more views (None: a guess)
    colour: np.ndarray | None
    yaw: float = 0.0  #: of its long side (degrees)
    held_by: str | None = None
    set_down: bool = False  #: carried since it was measured: solid is where the hand let go
    set_down_by: tuple[str, ...] = ()  #: the hands that let go of it since it was measured, in turn

    def let_go(self, move: np.ndarray, hand: str) -> None:
        """Carried by ``hand`` through the rigid ``move`` (grasp pose at release over grasp pose at the close) and set down there."""
        turned = math.degrees(math.atan2(move[1, 0], move[0, 0]))
        self.solid = _moved(self.solid, move)
        self.held_by, self.set_down, self.set_down_by = None, True, (*self.set_down_by, hand)
        self.bottom, self.yaw = float(self.solid[:, 2].min()), float(self.yaw + turned)


def nearness(point, center, size) -> float | None:
    """Normalised offset of a point from an object's centre: horizontal and vertical parts each divided by half the size
    plus CARRY_M, combined by hypot, or None once either part exceeds its limit."""
    wide, tall = _carry_limits(size)
    across, up = _gaps(point, center)
    if across <= wide and up <= tall:
        return math.hypot(across / wide, up / tall)
    return None


def _carry_limits(size) -> list[float]:
    """How far from an object's middle a close still catches it: across (horizontally) and up or down."""
    return [0.5 * float(size[axis]) + CARRY_M for axis in (0, 2)]


def _gaps(point, center) -> list[float]:
    """A point's horizontal and vertical distance from an object's middle."""
    return [math.hypot(point[0] - center[0], point[1] - center[1]), abs(point[2] - center[2])]


def _moved(points, move):
    turn, shift = move[:3, :3], move[:3, 3]
    return np.matmul(points, turn.T) + shift


def _rebased(pose, grasp: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, float)
    return pose @ np.linalg.inv(grasp)


class ObjectMemory:
    """Remembered objects by number, and what each hand carries.

    ``holding(arm)`` and ``grasp_frame(arm)`` tell about the hands now.
    """

    def __init__(self, holding, grasp_frame, log):
        self.objects: dict[int, Remembered] = {}
        self.carried: dict[str, dict[int, np.ndarray]] = {arm: {} for arm in SIDES}  #: number -> grasp pose its solid goes with
        self._holding, self._grasp_frame, self._log = holding, grasp_frame, log
        self._next = 1

    def new_number(self) -> int:
        self._next += 1
        return self._next - 1

    def carrier(self, number: int) -> str | None:
        """Which arm has this object in its carried set and still reports holding, or None if no arm does."""
        for arm in self.carried:
            if number not in self.carried[arm]:
                continue
            if self._holding(arm):
                return arm
        return None

    def in_any_hand(self, number: int) -> bool:
        for held in self.carried.values():
            if number in held:
                return True
        return False

    def solid_now(self, number: int) -> np.ndarray:
        """Its corners now: where last measured or set down, shifted by how the carrying hand has moved since."""
        solid = self.objects[number].solid
        arm = self.carrier(number)
        return solid if arm is None else _moved(solid, self._since(arm, number))

    def moved_m(self, number: int) -> float | None:
        """How far the hand carrying it has taken its middle since it was measured or let go of (None: no hand carries it)."""
        if self.carrier(number) is not None:
            then, now = self.objects[number].solid, self.solid_now(number)
            return float(np.linalg.norm(now.mean(axis=0) - then.mean(axis=0)))
        return None

    def _since(self, arm: str, number: int) -> np.ndarray:
        return _rebased(self._grasp_frame(arm), self.carried[arm][number])

    def grasped(self, pose, hand: str, pick: int | None = None) -> None:
        """A close at grasp pose ``pose`` caught something: the operator's ``pick`` when it is there, else the nearest object
        moves with the hand from now on."""
        pose = np.asarray(pose, float)
        self.released(pose, hand)
        caught = self._caught(pose[:3, 3], pick)
        if caught is None:
            return
        for arm in [arm for arm, held in self.carried.items() if arm != hand and caught in held]:
            self.objects[caught].let_go(self._since(arm, caught), arm)  # taken over: it is where the other hand has it
            del self.carried[arm][caught]
        self.carried[hand][caught] = pose.copy()
        self._note(hand, held=[caught], pick=pick)

    def _caught(self, grip: np.ndarray, pick: int | None) -> int | None:
        """The object a close at ``grip`` catches: ``pick`` when it is in reach, else the nearest in reach (None: nothing is)."""
        reach = {number: nearness(grip, self.solid_now(number).mean(axis=0), known.located.size) for number, known in self.objects.items()}
        within = [number for number, near in reach.items() if near is not None]
        return min(within, key=lambda number: (number != pick, reach[number]), default=None)

    def released(self, pose, hand: str) -> None:
        """``hand`` opened or dropped its load at ``pose``; everything it carried is set down where the hand took it."""
        let_go = self.carried.get(hand) or {}
        for number, grasp in let_go.items():
            move = _rebased(pose, grasp)
            if number in self.objects:
                self.objects[number].let_go(move, hand)
        if let_go:
            self._note(hand, set=sorted(let_go))
            self.carried[hand] = {}

    def _note(self, hand: str, **what) -> None:
        event = dict(kind="carry", arm=hand)
        event.update(what)
        self._log(event)

    def remember(self, known: Remembered) -> None:
        """Take in a new measurement; a hand goes on carrying it only when it was measured in that hand or about there."""
        located = known.located
        self.objects[located.id] = known
        for arm, held in self.carried.items():
            goes_on = known.held_by is None and located.id in held and self._holding(arm) \
                and nearness(self._grasp_frame(arm)[:3, 3], located.center_xyz, located.size) is not None
            if arm == known.held_by or goes_on:
                held[located.id] = self._grasp_frame(arm)
            else:
                held.pop(located.id, None)

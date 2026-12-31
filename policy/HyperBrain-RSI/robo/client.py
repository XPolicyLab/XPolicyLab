import json
import os
import sys
import urllib.request

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _exec_number():
    frame = sys._getframe(1)
    while frame is not None:
        filename = frame.f_code.co_filename
        if filename.startswith("<exec ") and filename.endswith(">"):
            number = filename[6:-1]
            return int(number) if number.isdigit() else None
        frame = frame.f_back
    return None


def _jsonable(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    raise TypeError(f"cannot send a {type(x).__name__} to robo")


class Robo:
    """The robot. Call robo functions as methods, e.g. robo.move("left", xyz=[-0.25, -0.1, 0.85]).

    Frame and units
      World frame in metres, z up: x points to the right in the head camera image, y away from the
      robot. Table top z = 0.765. Arm bases on the table top at left (-0.3, -0.45), right (0.3, -0.45).
      TCP: the grasp point between the finger pads. Pointing down, the fingertips reach 7.6 mm below
      it: a top-down grasp of something lying on the table needs z >= 0.773.
      rpy: gripper orientation in degrees, turns about the world x, y, z axes (roll, then pitch, then
      yaw) from [0, 0, 0] = pointing straight down, fingers closing along x. yaw > 0 turns it
      counter-clockwise seen from above (yaw 90: fingers close along y; yaw and yaw + 180 are the same
      grasp); roll > 0 tips the fingertips towards +y; pitch > 0 tips them towards -x. The start pose
      points horizontally at +y: rpy [90, 0, 0].
      Gripper: command 0 (closed) .. 1 (open). gap: distance between the finger pads (m), 0.088 when
      open; a gripper closed on an object stops at gap ~ the object's width, and gap 0 after closing
      means it holds nothing thicker than ~2 mm.

    Motion (uses env steps of 40 ms; the call returns once the motion is done)
      move(arm, xyz=None, rpy=None, relative=False, speed=1.0, path="auto", steady=False)
          move one arm's TCP to xyz with orientation rpy; an omitted xyz or rpy stays as it is.
          relative=True: xyz is an offset from the current TCP, rpy a turn of the current orientation.
          speed 0.05 .. 1 (full speed: <= 2 cm of TCP travel per step in the first and last 2 steps of a
          move, up to twice that between them, and so at any speed); use a low speed (e.g. 0.5) to
          lift or carry a held object so it does not slip out of the fingers.
          steady=True: the same pace at every step and at most 0.05 x speed rad per joint per step, for
          pushing or turning a held part into a tight fit; it takes about twice the steps.
          Straight TCP line when possible, else a joint-space path or one around obstacles; those swing
          the hand on an arc (result max_offset_m: how far the TCP strayed from the straight line).
          path="line": the straight line only; if it is out of reach nothing moves (error code
          "no_line"). Checks the table, the arm itself and the other arm before moving, not the objects
          on the table: a path through an object pushes or knocks it over. If the target cannot be
          reached safely nothing moves and error code is "unreachable" or "collision". result: tcp
          {xyz, rpy} reached, target, mode (line, joint, curobo), max_offset_m, steps (used, including
          2 settle steps, more while the joints still catch up), truncated, off_target: None, or
          {mm, deg} when the TCP stopped more than 1 cm / 5 deg from the target (on contact, or an
          arm that lags).
          An "unreachable" error ends with "reachable instead (absolute
          targets): ...": the same x, y at another height, the hand leaning further forward or turned
          to another yaw at the same point, or the other arm at this exact pose (poses only: the path
          there is not checked).
      move_both(left=None, right=None, speed=1.0, steady=False)
          both arms at once (speed and steady as for move), each a dict like {"xyz": [...], "rpy": [...], "relative": False, "path": "auto"}; they
          finish together. result: {"left": {tcp, target, mode}, "right": {...}, "steps", ...}
      gripper(arm, value)        command the opening, 0 (closed) .. 1 (open); 3-10 steps (ends once the fingers stop)
      wait(steps)                hold still
      home(open_grippers=True)   both arms back to the start pose; no collision checking
      move_joints(arm, joints)   six joint angles (rad) along a straight joint-space line; no collision checking
      look_at(point=None, arm=None, segment=None)
          move a wrist camera so it sees point ([x, y] or [x, y, z]) from a good angle for a second view;
          without arguments, the object of the last locate (after needs_second_view: look_at(), then
          locate again). Picks the arm unless given. ~35-50 steps. result: arm, tcp, distance, steps
      align(arm, target, mode="grasp_point", z=None, near=None, hint=None, above=0.0, tol_mm=2.0)
          close the last few cm on a target seen by that arm's own wrist camera: measure, move a little,
          repeat (at most 8 measurements, ~10-25 steps). Start pointing down, 5-20 cm above the target
          point and within ~3 cm of it sideways (e.g. 8-10 cm above a bowl's rim point); it descends
          up to 4 cm per correction. target: text, the words that worked for locate ("white bowl":
          close up a bare "bowl" is recognised less), or a world point [x, y, z].
          mode "grasp_point": with near= (a world point on the target, e.g. locate's centre_xyz +
          radius towards your gripper, at top_z) or hint= (a wrist pixel), the rim point of a round
          object in that direction, fingers turned to close across the wall; the TCP ends on that point
          at its height. Give near or hint: close up the object is cut by the image border and is
          only taken where the reference says it is. "over_point": above the target's centre by
          `above` m. z: the target's height (e.g. a bowl's top_z from locate); without it two
          successive views measure it. result: ok, tcp, error_mm per correction, measurement
          {target_xyz, quality}; ok False with error {code: not_found | fit_failed | not_in_view |
          low_quality | diverging | not_converged | unreachable | collision} leaves the arm where it is.
          After not_found: the same call from the same pose sees the same image and fails again; look
          (obs) and call with hint= a wrist pixel on the rim where to grasp, or raise the gripper ~5 cm
          so more of the object is in view.
      Costs: at least 1 step per 2 cm of TCP travel and per 3 deg of the largest joint turn, plus 2
      settle steps after a move (up to 8 more while the joints catch up); e.g. 5 cm ~7, 10 cm ~8-12, yaw 45 deg ~18, yaw 90 ~34, start pose to
      pointing down above the table ~33-47.

    Looking (free: no steps)
      status()   result: {"arms": {"left": {...}, "right": {...}}}; each arm has tcp {xyz, rpy},
                 gripper (opening 0..1, recovered from the simulator's gripper target and the last
                 command), gripper_target, gripper_cmd, gap (m), joints (rad), ee_pose (wrist flange)
      obs()      save the head, left wrist and right wrist images; you see them in the next message.
                 result: images (paths), arms (as status)
      locate(text, hint=None, height=None)
          find and measure an object described in words, e.g. "blue bowl", in the current images.
          result: ok; center_xyz, bottom_z, top_z, height_m, length_m, width_m, yaw_deg (long axis,
          from +x), grasp_yaw (the yaw for a top-down grasp across the narrow side), shape, quality
          {views, height_source, on_table, ...}; candidates (every instance in the starting view:
          index = the number drawn on the overlay, score, box, uv, table_xy) and chosen; overlay (you
          see it in the next message). hint=[u, v]: a pixel of the head image on the wanted
          instance. When ok is False, error {code: not_found | ambiguous | fit_failed |
          needs_second_view, message} and the candidates tell you how to retry. A failed locate
          still has top-level ok True: check result["ok"] and result["error"].
          One camera cannot tell a tall object from a flat one nearer by, so the height needs a
          second view. quality.height_source: "measured" (a wrist camera saw it too), "sibling N"
          (from candidate N, an identical-looking object a wrist camera saw), "given" (your height=).
          needs_second_view: only one camera sees it and nothing identical was measured. approx_xy
          (its centre if it is 6 cm tall; ~1 cm off for bowls) and approx_xy_range (the centre for
          heights from 2 cm to the tallest its outline allows) say where to look: move a wrist
          camera so it sees the object and call again, or pass height= from an earlier
          measurement of the same or an identical object.
      point_at(camera, u, v, z=None)  the 3D point under pixel (u, v) (column, row) of camera "head",
                 "left" or "right": xyz, method ("triangulated", or "table": taken to lie on the table
                 top); takes a few seconds. z=: the height of a horizontal surface the point lies on (an
                 object's measured top_z): xyz is where the pixel's ray meets that plane, method "plane"
      table_plane()  the table height measured from the images: z, tilt_deg, ok; takes a few seconds

    Records
      subgoal(id, note="")       mark the start of a subgoal from the task notes, e.g. subgoal("S2")
      check(item, passed, note="")  record your judgement of a Done checklist item
      done(note="")              end the episode now; the scene is scored as it is

    Each call returns a dict {"ok", "fn", "result", "error", "steps_used", "steps_left",
    "sim_s_left"}; when ok is False, error holds {"code", "message"}. align, like locate,
    reports its own failure as result["ok"] False with result["error"] while top-level ok is True.
    """

    def __init__(self, url=None):
        self._url = (url or os.environ["ROBO_URL"]).rstrip("/")
        self._images = []

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args, **kwargs):
            reply = self._post("/call", {"fn": name, "args": list(args), "kwargs": kwargs,
                                         "exec": _exec_number()})
            result = reply.get("result") if isinstance(reply, dict) and reply.get("ok") else None
            if isinstance(result, dict):
                if name == "obs" and isinstance(result.get("images"), dict):
                    self._images.append(dict(result["images"]))
                elif name == "locate" and result.get("overlay"):
                    self._images.append({f"locate({result.get('text')!r}) overlay, {result.get('camera')} camera":
                                         result["overlay"]})
            return reply

        call.__name__ = name
        return call

    def _post(self, path, body):
        request = urllib.request.Request(self._url + path, data=json.dumps(body, default=_jsonable).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with _OPENER.open(request) as response:
            return json.loads(response.read())

    def _take_images(self):
        images, self._images = self._images, []
        return images


    def _peek(self):
        return self._post("/peek", {})

    def _log(self, record):
        return self._post("/log", record)

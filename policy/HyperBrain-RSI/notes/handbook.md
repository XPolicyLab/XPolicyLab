# RoboDojo handbook

These entries hold for every task and add to the robo reference above. Where the task description or a task tool's docstring say otherwise, follow them. Each section numbers its own entries (R rules, P primitives, M practices, F failure patterns); a new entry may replace an older one and names it.

## Rules

- R1 End every episode with both grippers open and both arms at the start pose, unless the task description says otherwise.
- R2 Where the task description or a task tool's docstring differ from the general guidance above, follow the task description and docstring.
- R3 Avoid unnecessary test moves that could disturb placed objects, trigger extra presses, lift objects that should stay down, or spill contents.

## Primitives

- P1 A move or move_both can fail without moving (unreachable, no_line, collision). Test ok after every call and have the next candidate ready in the same program.
- P2 needs_second_view is a common reply of locate; plan for it. A wrist camera pointing down about 15 cm above the objects, or the arms parked out of the head camera's view so that each wrist camera sees its half of the table, gives the second view without look_at.
- P3 An arm or gripper in the head camera's view hides what lies under it: move it aside before measuring.
- P4 locate matches the colour, shape and kind of an object, not its meaning (digits, letters, printed words, which one is bigger). Describe objects by their look, and pick among look-alikes with hint=[u, v] on the head image.
- P5 point_at with method "table" assumes the point lies on the table top; for anything above the table use only a "triangulated" result, or pass z= when the point lies on a horizontal surface whose height you measured (an object's top_z). A wrist camera looking down from close above gives the most exact point.
- P6 align measures its target on a horizontal plane in the arm's own wrist camera and turns the yaw only while the gripper points down. It cannot measure a target on a vertical face (a socket, a keyhole, a hole in a wall) or approached from the side; there, measure close up with a wrist camera through locate or point_at. When align fails, fall back to the located position.
- P7 home() does not check collisions: lift the grippers about 5 cm clear of every object before calling it.
- P8 A run_python call is stopped after 15 minutes and the session restarts, losing its variables. Give a long tool call a program of its own and print what you will need afterwards.

## Practices

- M1 Measure everything at the start, before the first arm moves, and keep the results: later the arms hide objects or bump them. Measure again only what moved.
- M2 Each arm works the objects on its own half of the table; the robot's left is the head image's left. Put a target both arms need near the middle. When no arm reaches from pick to place, relay: one arm sets the object down on free table near the middle and the other takes it there.
- M3 In a handover in the air, the taking hand closes first, then the giving hand opens.
- M4 Grasp a lying object from above with the gripper pointing down, fingers across its narrow side, at its balance point: gripped away from it, a long object hangs one end down and slips or lands tilted. Turn the wrist only after lifting clear.
- M5 Put an object down by lowering it until it nearly rests on its target, opening fully, and lifting straight up; let go from higher and it shifts and turns as it lands. Never open on a tipped container: turn it upright first.
- M6 Keep the whole hand, fingers included, and what it holds clear of the objects already placed, and order the work so that no later move passes near them. Cross above them level, never sideways at their height.
- M7 Insert in short steps. A hand that stops high, or an object that slides up in the fingers, means it is blocked: lift, shift a few mm, try again.
- M8 After a failed call, deal with the hand first: if it still holds the object, set it down (upright, if it is a container) before anything else. Then locate the object again where it now lies, put back any neighbour that was knocked, and call the tool again.
- M9 Give a failing item one more try with one change; if it fails again, do the other items and come back while the steps allow. Complete the primary subgoals reliably before spending steps on minor adjustments.
- M10 Before each new object or retry, compare steps_left with what that action has cost so far plus the final release and home (about 45 steps). Start nothing the steps cannot finish; when short, put down what is in hand and finish.
- M11 Do not call home() between objects (it moves both arms); the idle arm waits at its start pose or out of the way.
- M12 To choose among look-alike objects, compare them in the same image and name a match only when kind, shape and colours all agree.
- M13 Moving things (a conveyor, an opponent's arm) move only while steps run: wait in short chunks and look after each.

## Failure patterns

- F1 Placed objects knocked, pushed or tipped by a later move or by the idle hand. Follow M6 and look after each placement (obs is free).
- F2 A held object dropped on the way: check the grip after lifting and before a long carry; if it slipped, put it down and grip again (M4, M8).

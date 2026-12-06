# Studying the demonstrations (all tasks)

## 0. What you produce

After studying the demonstrations, write an episode operation summary. You will plan from it for the whole episode,
so it must answer: how do the demonstrations get this task done, how should it be done in the current layout, and
what shows after each stage that it worked.

Describe methods and evidence. Do not copy absolute positions from demonstrations; measure the current layout.

Level of detail: a stage you cannot execute from the summary alone is not described yet. Every stage that grasps,
carries, hands over, contacts or releases needs its numbers from the tables: direction and length of the last
approach, hand height at the close, the first move after the close, the straight lift before any turn, the turn
angle, the final descent, the release condition, the steps. "Grasp the part and move it to the target" is not a
stage description.

## 1. Order of study

1. Read the statistics before the images. They cover every demonstration and show what is constant and what
   varies; a handful of images can make a coincidence look like a rule.
2. Cut each demonstration at its gripper events. Every close or open is a stage boundary. List step, arm and
   event first: that is the skeleton of the task.
3. Answer the questions of section 2 for every stage, each with its evidence: a row of the statistics, or a
   demonstration id and step.
4. Compare with the current head image: which demonstrations resemble the current layout, which variant applies.
5. Check your conclusions with run_python on the tables in the sandbox. Compute claims such as "every
   demonstration uses this arm" or "they all release at this height" before writing them.

## 2. Questions for each stage

### 2.1 Structure
- What is the finished state: where each object is, its orientation, grippers open or still holding, arms returned
  to their initial poses or not?
- Read the task text for the completion condition. If it names something measurable (a depth, a height, a
  distance, fully inside, a count, an order), write the quantity, between which two features of which objects it
  is measured, and how you will measure it in this episode. Then look at how far past that condition the
  demonstrations go before they stop: that margin is your target, not the bare threshold.
  When the quantity is a robot motion you can compute (how high the hand rises between repeats, how far it
  travels after contact, the total turn applied over all cycles), compute it from the demonstration data with
  run_python and write the smallest and the median value across demonstrations. "Unmeasured" is not an
  acceptable entry for such a quantity. Aim for the demonstration median.
- How many subgoals, in what order? One at a time, or one cycle repeated several times?
- What touches each thing that has to move: the fingers, or a tool held by the fingers? And how is it moved:
  grasped, lifted, carried and released; pushed along the surface with nothing gripped; or poured out of a
  container? Write this per object. It is part of the task, not a detail of the demonstrations.
- When there are several similar objects or targets, how is each one told apart and matched (position, order,
  colour, size)? Identify each separately in the current scene; do not assume equal spacing or a fixed order.
- Are the gripper event sequences the same in all demonstrations? How many distinct sequences, how many
  demonstrations each? Different sequences usually mean different variants of the method.

- Do the demonstrations handle the objects in the same order? If not, hold # k is a different object in each
  demonstration and the per-hold rows mix them: take the amounts from the table of all holds pooled, and state
  the rule that decides the order (or that any order is used). Objects in the current image that appear in no
  demonstration are not part of the task.

### 2.2 Which arm
- Which arm makes each grasp, and how does that relate to the side of the table the grasped object is on? Count it
  from the per-demonstration table.
- Is there a handover? In the air between the hands, or by setting the object down for the other hand?
- What is the handover for: reach, a change of grasp or orientation, or habit? Compare the grasp location and the
  object's orientation before and after it. If neither changes, it is probably for reach.
- In the current layout, can one arm carry the object from pickup to the end? If some demonstrations succeed
  without a handover, note what their layouts have in common.
- A handover in the demonstrations is a means, not a subgoal. If the pickup grasp already allows the final pose
  and the target is within that arm's reach, keeping the grasp is shorter and safer. If a handover is needed,
  decide it at the start of the episode, not after several rejected reaches.
- When the object cannot be reached by the arm that must use it: do the demonstrations pass it in the air, or set
  it down on a clear patch for the other arm? Where is the receiving hand while the first hand picks up?
- What does the idle arm do? Does it move somewhere to give a view?
- At a handover, where is the receiving hand relative to the giving hand when it closes: the offset between the
  two grasp points along the receiving hand's tool axis, along its jaw axis and sideways, and the angle between
  the two tool axes? Compute it over all demonstrations from trajectories.npz. When it varies by only a few
  millimetres it is the grasp itself: reproduce it to the millimetre.

- For each stage, which way does the hand point? From all_demos.csv or trajectories.npz give the tool axis and
  the jaw axis in world terms (down, toward the robot, to the left ...) at the close, at the staging pose and at
  the release, with how much they vary over the demonstrations, and say roughly how the arm is folded there
  (hand below or beside the elbow, wrist bent which way). These are orientations the arm can reach at those
  places; another orientation at the same place may not be reachable.

### 2.3 Grasp
- Just before the jaws close, which part of the object is between the pads? Which two faces do they hold?
- Which part of the object is deliberately left free: the end that will enter something, the face that will
  touch the target, the section the other hand will take?
- Approach direction: from above, from the side, oblique? How does the jaw axis relate to the object's long axis
  and to its thin dimension?
- Where on the object is the grasp, in relative terms: near which end, how high above its support?
- How deep is the grasp: do the pads overlap the two held faces, or only catch an edge? At what height of the
  object's body do they sit (near the top edge, mid-height, near the support)?
- A hollow thing (a cup, a bowl, a box, a bag): is it held around its body, by a handle, or by its wall with
  one pad inside and one outside? Which side of the rim, relative to where it will be tipped, hung or set down?
- How far is the grasp from the object's working end? A grasp far from the working end leaves a long lever: the
  end droops, swings and drifts. Note the distance the demonstrations use.
- A long or flat part: is it held by one hand or by both, near the middle or at an end, and does it stay level
  while carried? A part held at one end pivots.
- Where is the grasp relative to the object's middle, along its length and across it? An object held away from
  its middle hangs from the pads: it swings and turns in them when the hand turns or stops, and more so the
  heavier and longer it is. Give the distance from the grasp to the middle as a share of the object's length,
  and say which way the longer side hangs.
- How wide is the gripper before the grasp, and what is the close command? Recorded gripper values are commands,
  not measured openings: they do not show how thick the held object is.
- After the grasp, is there a small lift before the carry? How high, how fast?
- Read the "around each gripper event" table for every close: the direction and length of the last approach, the
  hand height at which the jaws close, whether the hand is still while they close, and how the hand first moves
  afterwards (straight up, back along the tool axis, or sideways, and how far before anything else). A part that
  sits in a holder, slot or stack comes out only along one direction: that first move is it. Copy these numbers
  into the stage table.
- Look at the wrist views just after the close and once the hand moves off: which part of the object is between
  the pads, how much of it shows beyond the fingertips, and whether it has left its support.

- What do the demonstrations command to hold the object? Read the gripper command during each hold from
  trajectories.npz: does it go to fully closed and let the object stop the jaws, or does it stop at a width?
  Give the commanded value and the value the jaws settle at, median and range. And how deep does the object sit
  in the jaws at the close: in the wrist views at "just closed", how far past the object's near face do the
  fingertips reach, as a share of the pad length, and how far below the object's top or above its support is
  the hand? Write the hold command and this depth for each held object into the key numbers of the summary.

### 2.4 Does the grasp last to the end
- With this grasp, are the later poses possible: turning the object to the required orientation, aligning it,
  and withdrawing from the target?
- How much distance is left between the end of the object that will meet the target and the nearest finger? Is it
  enough for the required insertion or placement depth?
- Measure that distance to the lowest point of the fingers in the final pose, not to the pad centre.
- Plan the final pose before the grasp or the handover that leads to it: is that pose reachable for this arm with
  the palm on the side the demonstrations show?
- For stacking or assembly: at the highest tier, can the hand still reach and still withdraw? Lower tiers that
  went well do not show this. Where do the demonstrations assemble, and is that place a requirement or only
  clear space? A nearer clear site with room for every tier and for the withdrawal is as good.

### 2.5 Carry and reorientation
- Where is the object turned to its final orientation: at the pickup, in clear space during the carry, or above
  the target? Use the rotation column of the phase table.
- How many degrees, in one move or several? Is the rotation combined with the lift or separate?
- Is the carry a straight line, or a lift followed by a translation? How high does it go? Read the
  "while it holds something" table: how far the hand rises straight up before the turn starts, where the turn
  ends, the highest point, and how long and how fast the final descent before the release is. Copy these numbers
  into the stage table: they are the path, not a detail. The head-camera sheet shows the hand at the start of the
  turn and at the highest point: look at where the free end of the held part is relative to the table and the
  fixtures at those moments.
- Read the "parts of each hold" table for every hold, including a hold that is never released: it lists each
  turn and each move in order, with its steps, its size and its peak rate. Copy these parts into the stage table.
  A turn or a carry of a held part is done in the demonstrated number of parts and at about the demonstrated
  pace: plan it as one motion of about that many steps. Do not slow it down and do not cut it into pieces with
  stops between them. If the controller cannot reach that pace, write that in the summary with the pace you
  expect instead.
- The whole turn of each hold: add up its turns. How many degrees in total, about which axis (give it relative
  to the jaw axis and to the object's long axis), and what is the peak rate? During the turn, is the object
  carried by one hand alone, by both, or resting on something? If the demonstrations change hands or set the
  object down and take it again to reach the final orientation, where in the turn do they do it? Compute these
  from trajectories.npz when the tables do not give them.
- The way of the held object, not only of the hand. From the wrist views and the head view: how far does the
  object reach beyond the fingertips, and in which direction? Where does the hand stop last before the object
  goes to its place (the staging pose): how far from the target, on which side, at what height above it? Along
  which line does the object travel from there, and how close does any part of it come to the things around
  the target (a fixture, a wall, a neighbour already in place)? Give the staging offset and the entry line
  relative to the target feature.

### 2.6 Alignment before contact
- Which feature of the held object is aligned with which feature of the target? State it as feature to feature
  (an end over a hole centre, an edge along a slot, the midpoint of two points over a pair of holes), not as
  gripper to target.
- How far above the target is the object when aligned? How do the object's axis and the target's axis relate?
- Does the demonstration pause there? For how many steps?
- For a part placed on other parts: which face of it stays up from pickup to placement, where do its supports
  sit along its length, how is it centred on the layer below and which of its edges is parallel to which edge
  below? State these as relations between the parts.
- The target feature is the opening or seat itself (its rim centre and its direction), not the body that carries
  it. Which exact feature do the demonstrations aim at when several similar ones are close together?

### 2.7 Contact motion
- Along which direction does the object enter: its own axis, straight down, something else?
- In one move or in several short ones? How long is each? How much slower than the carry? In the phase table,
  phases with clearly lower peak speed are the contact phases.
- For a repeated action (turn, release, turn back, regrasp): how many steps per cycle, how many cycles? Treat the
  cycle count as a budget reference, not as evidence of completion.
- For a repeated action, how much progress does one cycle make (degrees turned, distance advanced), and how much
  does the hand move in the cycle to produce it? Total required progress divided by progress per cycle is the
  number of cycles you need; multiply by steps per cycle and compare with the steps the demonstrations spend on this action.
- For a strike, press or tap: from what height and at what speed does the tool arrive, where on the target does
  it land, how long does it stay, and how far does it lift before the next one?
- For every contact stage: how fast does the hand move along the contact direction during the approach (the
  peak of that move, median and range over all demonstrations), how fast in the last steps before the contact,
  how much does it turn there, and how far does it go on afterwards? Compute these from trajectories.npz over
  all contacts of all demonstrations. The last step before a contact is already slowed by the contact itself:
  it does not show the speed the demonstrator arrived with. Some contacts arrive at rest, some arrive slowly
  and keep pushing, some arrive moving and come away again: write which kind this one is, with the peak speed
  of its approach and its range, into the key amounts.
- For a tilt or a turn under load: about which axis, and how does that axis lie relative to the jaw axis? Is
  there a pause when the effect first starts, before the motion continues?
- Does the hand height change during contact?
- The stroke and the pace of a contact motion come from the demonstrations (in the "parts of each hold" table,
  the move just before the hold ends or before its last turn): how long it is, how many steps, whether it is one
  move. Do not replace them with a cautious default of your own. If you plan to enter more slowly or in more
  pieces than the demonstrations, say why.
- When the hold ends with a turn, how large is that turn as a whole part of the hold, not only in the last
  phase-table row?

- A contact made without a gripper event (pushing, sweeping, pressing): read the table of the stretches in which
  a hand holds nothing. How low is the hand, how far does it travel horizontally in one part, in how many steps
  and at what pace? How many separate strokes are there, and where does the hand lift and go back between them?
  Where does a stroke start relative to the thing it moves, and where does it stop relative to the goal?

- Does the thing that is moved have to get onto or over something on its way (a lip, a rim, a step, an edge)?
  How do the demonstrations get it over: how fast is the tool moving at that moment (mm per step), at what
  height and angle does the tool meet the thing, is the stroke one continuous move through the edge or does it
  stop before it, and does the other hand hold, press down or tilt what receives it? Compute the speed at the
  edge from trajectories.npz.

### 2.8 Release and withdrawal
- Under what condition do the jaws open: the object already supported by the target, already resting, or in the
  air?
- In which direction does the hand leave after opening: back along the approach, upward, sideways? How far before
  any sideways move?
- When other things already stand or hang near the place (earlier subgoals, fixtures): which way do the hand
  and the forearm go after the release so that they pass none of them, and how far do they go before the arm
  turns or swings toward its next place? Read it from the first moves after the open in trajectories.npz and
  from the head view.
- In a handover: does the giver open only after the receiver holds, or at the same time? How does the giver retreat?
  Read the "around each gripper event" rows of the receiver's close and the giver's open: how many steps apart
  they are, whether both hands are still in between, which part of the object the giver leaves free for the
  receiver, how the two jaw axes are oriented to each other, and in which direction and how far the giver backs
  out before the receiver moves at all. A small or thin object leaves little to hold: note how much of it each
  hand has.

### 2.9 What is visible at the end of each stage
- At each stage boundary, what do the head view and the wrist views show? Which camera sees the critical region?
- Write what "done" looks like for each stage, and what "not done" would look like. You will check yourself
  against this.

- For each finished item, what does the last frame of the detailed demonstrations show that can be compared
  later: how much of the item is still visible above or outside what holds it, which way it leans and by how
  much, which edges line up, where the tools and both hands are? Describe it per item in the head view and in
  the wrist view if one shows it, and note the demonstration id and step of a clear example, so that your own
  result can be laid beside it at the end.

### 2.10 Steps
- Steps per stage: median and range. Steps for the whole demonstration.
- The step limit of this episode is not given to you, and it is not the length of the demonstrations: the
  episode can end at any step. Do not guess a limit. Plan so that whatever has been finished when the episode
  ends is complete and counted.
- Progress table: for each subgoal in the order the demonstrations do them, the step count at which the
  demonstrations have finished it (release done, hand clear), computed with run_python over all
  demonstrations: the median, and next to it 1.5 times the median. Add a last row for the end of the
  demonstration (arms returned, if they return). During the episode you compare your own step count with this
  table after every subgoal. Planning from images is slower than a demonstrator's hand: up to 1.5 times the
  demonstrated median is normal; beyond that you are late.
- Steps from the last release to the end of the demonstration: this is how long the finish takes. The finish
  starts as soon as the last subgoal is done, never later.
- Steps for one complete subgoal (pickup to release), and for each subgoal separately when the subgoals differ
  (median and range), in the order the demonstrations do them. From these set a give-up line for each subgoal
  before the episode starts: the number of steps after which you leave it unfinished and go to the next one. A
  subgoal that has taken about twice its demonstrated steps without its sign of completion is over that line
  unless every other subgoal is already done. A subgoal that has failed only once, with its object still where
  a hand can come down on it, gets one more attempt before the line applies. Write the line as a number of
  steps for each subgoal.
- Before you set give-up lines, decide from the task text whether it fixes the order of the subgoals, and
  write that into the summary. When the order is fixed there are no give-up lines: a later subgoal may not be
  started before the current one is done.
- Which stages run at full speed and which are slow? Slow down only where the demonstrations do.

### 2.11 Techniques used on purpose

Demonstrators do some things that the bare task does not require, because they make the task work. Find them:
what nearly every demonstration does although a shorter way exists. For each, say what it is for.
- The free arm: where is it during each contact stage, and where does its wrist camera point? Open the wrist-camera
  images of that stage: does one camera show both the working end of the held part and the target feature? If the
  demonstrations bring a camera there, you will need that view too.
- Before a tight contact: is there a pause, a re-grasp, a small correction, a change of the wrist angle? What has
  become visible or aligned after it that was not before?
- During a continuous motion (tilting, turning, sliding, pressing): does the hand translate while it rotates? Which
  point of the held part stays over the target, and which parts of the hand and the part stay clear of the target?
- When a motion is repeated with re-grasps (turn, release, turn back, grip again): is the part left supported by
  the target while the gripper is open? Which faces do the finger pads press, and how are they oriented to those
  faces?
- After the action: what is done with the tool or container (set down where, in what orientation), and is there a
  last look at the result before the arms leave?
- Order: when several equal subgoals exist, which is done first, and does that keep the later ones reachable and
  visible?
Write each technique as a rule you will follow in this episode, with the share of demonstrations that show it.
Do not invent a technique the material does not show.

### 2.12 Waiting, things that move without you, and things to remember

Some scenes change without the robot: another arm or actor acts, a belt carries objects, something is shown and
then hidden. Gripper events do not mark these parts of a demonstration, so look for them on purpose.
- Before the first gripper event and between events: are both hands still for a long stretch? Compute from
  trajectories.npz where and for how many steps both hands are still, median and range. Compare the head-camera
  views before and after such a stretch: what changed in the scene that the robot did not do?
- What is the robot waiting for? Write the visible event that ends the wait (what appears, stops, returns or
  comes to rest, and where), in which camera, and what the scene looks like while the wait must go on. Is the
  wait the same length in every demonstration, or does it depend on the scene?
- Does the task text require the robot not to act during that time? What would acting early spoil?
- What must be noticed during the wait and used later (an order, an appearance, a position, a number, what lies
  under something that will be covered)? Say when it is visible, when it stops being visible, and what exactly
  must be written down so that it can be used after it is gone.
- Does that information arrive in parts over time? Then one look at the end of the wait is not enough: say how
  often the scene must be looked at during the wait to catch every part.
- Is the object the robot acts on moving when the robot acts? From the demonstrations: where is the hand when it
  closes, and is that place the same in every demonstration? Where does the hand wait before? How many steps
  pass between the start of its last move and the close? Is the object taken while it moves or after it has
  stopped? Estimate from two head-camera views with known steps how far it travels per step.
- After the robot's own action, does it wait again for the scene (the other actor's next turn, the next object)?
  How many such rounds are there and how many steps does each take?
Put every wait into the stage table of the summary as its own row: what ends it, its length in steps, what must
be noticed during it. If none of this applies, write "nothing in the scene changes without the robot" and go on.

### 2.13 Things that change shape

Cloth, a bag, a cord, a soft or folding thing has no single pose: where one part is does not tell where the
others are, and it lies differently each time. For such a thing answer these as well.
- Which part does each hand take: a corner, an edge, a seam, the middle of a side? Open the wrist-camera views at
  each close: which feature is between the pads, how much material, one layer or several? Compare the hand
  height at the close with the surface the thing lies on: is the material pinched up off the surface?
- Do both hands act together? From trajectories.npz: do they close within a few steps of each other, and does
  the distance between the two grasp points stay the same while they move (kept taut) or shrink (slack)?
- The path of each move of the material: how high above the grasp does the hand go, is the path an arc (up,
  across, down) or a slide along the surface, and where is the material released relative to where it was
  taken, as a vector and as a place on the thing (onto which edge, line or feature)? Is it laid down (descend,
  then open) or dropped? How many steps does the move take?
- After the release: does a hand press or smooth the material, and how does the hand leave without dragging it
  (straight up, how far)?
- Give grasp and release places relative to the thing's visible outline (a corner, a fraction along an edge),
  not as table coordinates. Check with demonstrations in which the thing lies differently: do the grasp points
  move with it?
- What does the thing look like after each step: its outline, which features are hidden or visible, which edges
  line up? This is the check of the step, because there is no rigid pose to measure.
- Does a later step rely on the result of an earlier one staying in place? What would undo it?
- What must be located at the start of the episode (outline, corners, the features to be taken), and in which
  camera are they visible?
Something that leaves the thing you hold and travels on its own (a liquid, grains, loose pieces tipped out) does
not land under the opening it leaves from. For such a thing answer these as well.
- In the head views of the detailed demonstrations, find the frames in which it is in the air. Where does it
  leave the held thing, and where does it meet the receiving thing or the surface? Measure the horizontal
  distance between the two and the drop between them, at the tilt at which it first comes out and at the
  steepest tilt. Does the landing place move as the tilt grows, and which way?
- Where is the opening of the held thing relative to the receiving opening when it first comes out: how high
  above its rim, how far to which side of its centre? What do the demonstrations keep over the receiving
  centre: the opening, or the place where the stream lands?
- At what tilt does it first come out, and how fast is the tilt growing at that moment? Do the demonstrations
  hold or slow the tilt there before going on?
- Is the receiving thing free to move or tip? How near does the held thing or the hand come to it, and on which
  side? What would push it?
- How is the end recognised: nothing more leaves at a steep tilt, for how many steps?
If nothing in the task changes shape or leaves the thing you hold, write so and go on.

## 3. Constant and variable
- What every demonstration does the same way (the grasped region, the approach direction, the aligned features,
  the release condition) is the core method. Follow it.
- For what varies with the layout (which arm, which subgoal first, handover or not, where to assemble), find what
  it depends on and write a condition: "when the object is on this side ..., otherwise ...".
- For what appears in only a few demonstrations, state how many and what is special about their layouts. It may
  be necessary for such layouts or it may be incidental.
- Use relative quantities: offsets from object features, heights above the support, angles, steps. Do not record
  absolute positions or object sizes; these are measured again in every episode.

## 4. What the demonstrations do not tell you
- Every demonstration succeeds. They do not show what failure looks like or how to recover. For each stage, think
  where it is most likely to go wrong and how the views would differ.
- The demonstrator can feel whether the object is held; you cannot. Where the demonstrations do not check, you
  may need one check.
- Gripper values are commands. A closed command is not a held object.
- The demonstrations show one way that works, not the only one. What they all do is the method; where they
  do it (which clear patch, which side) is often only circumstance.
- A demonstration count (strokes, tilts, steps) is what was enough there. It is a budget reference; you may need
  more, and you stop on evidence, not on the count.
- The demonstration layouts differ from the current one. From a demonstration far from the current layout, take
  the method, not the positions.

## 5. The summary
Write it in this structure. Give the basis of every item (the statistics, or a demonstration id and step), and
keep what the material shows apart from your inferences.

1. Finished state: objects, orientations, grippers, arms.
2. Stage table: one row per stage with arm, action, grasped region or aligned features, direction, steps, and the
   sign that it is done.
3. Arm rule: which arm for the current layout, handover or not, and why.
4. Key geometry: the end left free by the grasp, the aligned feature pair, approach and entry directions, the
   release condition. For each stage the hand orientation (tool axis and jaw axis in world terms) at the close,
   at the staging pose and at the release. For each held object: where the grasp is relative to its middle, how
   far it reaches beyond the fingertips, the staging pose and the entry line relative to the target feature, the
   smallest distance to the things around the target, and the way the arm leaves after the release.
5. Step plan: steps per stage, steps per subgoal, total, the progress table (cumulative steps at the end of
   each subgoal: median and 1.5 times the median), steps the finish takes; for a repeated action, cycles needed
   and steps per cycle. The give-up line of each subgoal in steps.
6. Checks: after each stage, which camera and what to look for.
7. Measure first: what must be measured at the start of this episode to choose between variants.
8. Open points: where demonstrations disagree, or what you could not see clearly.
9. Technique rules: the deliberate techniques of section 2.11, each as one rule with its purpose and its
   support (how many demonstrations).
10. Completion measure: the quantity the task text asks for, how you will measure it, and the value you aim for
   (the demonstrations' margin, not the bare threshold).

11. Key amounts, for every task and every stage: a table of the amounts you will reproduce, each with the
   demonstrations' median and range and where it comes from (a statistics row, or your own run_python result on
   all_demos.csv or trajectories.npz). Amounts, not positions: how high above the part the hand is before it
   comes down, where on the part and how far the jaws close, how far up before moving sideways or turning, how
   high it carries, how much it turns and where, how far above the target it lines up, how far and how fast it
   goes in, how far the part is past the stated condition when the hand stops, how far it backs out and in
   which direction, and for a repeated action how many times, how much each time and in total. For each hold
   the whole turn in degrees with its peak rate and whether the object is supported during it; for something
   that leaves the held thing, how far from the opening it lands and how that changes with the tilt. Give a number
   for each one that applies to the stage; compute it when no table has it. During the episode use these amounts
   as your defaults and depart from one only for a reason you can name from the current scene.
   For an action the demonstrations repeat, their total is your target: plan that many full-size repeats from
   the start, do not stop earlier because your own estimate says the condition is met, and do not add more once
   you have applied the demonstrated total.

## 6. General rules for execution
- Steps are the scarcest resource, and you do not know how many this episode has: it can end at any step.
  After each subgoal, compare the steps you have used with the progress table of the summary. Up to 1.5 times
  the demonstrated median at that point is normal: keep working as planned. Beyond 1.5 times you are late:
  from here on do every later stage in its lean form, and say in your notes that you have switched.
  The lean form: go from where the hand is straight to the next working pose when that path is clear, with
  no extra hover point on the way, no retreat to a rest pose between subgoals and no return to a viewing
  pose; put moves that need no look in between into one action; keep the demonstrated pace for transit
  moves and contact moves alike, and do not move faster to catch up: the steps are saved by making fewer
  moves, not quicker ones; make no probing move and no move
  whose only purpose is a view, and judge from the views that come after working moves; do not redo
  something that already meets the task text to make it neater.
  What stays in the lean form: the approach direction and the clearance each contact needs, the check after
  each subgoal, and every required step. Never skip a required step to catch up.
- Finish each subgoal completely before you start the next one: the object in place, the gripper open, the
  hand clear of it, and every condition the task text states for that step met. When the task text lists
  scoring milestones, each milestone is such a unit. A subgoal that is still held or half placed when the
  episode ends may count for nothing. Do not work on two subgoals at once unless the demonstrations do.
- Use normal speed everywhere except at the moment of contact. Slow carrying, many small moves and extra gripper
  cycles add up to a large part of the budget.
- Verify each subgoal once; verify again only on new evidence of a problem.
- A problem calls for a different approach, not a stop and not a millimetre adjustment. Change a rejected plan
  materially: another arm, another approach direction, another spacing.
- The kind of contact is not yours to change. What the demonstrations grasp, lift, carry and release, you do
  not push, sweep, roll, knock or throw to its place, also not after it was dropped: pick it up again. What
  they move with a tool, the fingers do not touch. What they push with nothing gripped, you do not grip and
  drag. Change the arm, the direction, the spacing or the grasp point, not this.
- When the task has an order, do nothing out of it, not even for a moment: a later step done early is not
  undone by putting things back.
- Lift only the thing you mean to lift. If a neighbour rises or is dragged along with it, set both down and
  grasp again clear of the neighbour.
- An arm that stops early has touched something. The gripper command planned for arrival did not run; plan again
  from the actual pose.
- A close command, an arrival, or an empty source location is not possession. The object must move with the hand.
- Insertion depth is the object's own progress, such as the position of its end. Hand travel does not count:
  the object may have slipped in the fingers.
- A held part sweeps the space around the hand when the hand turns. Before a large turn, lift straight up at
  least as far as the demonstrations do before their turn starts, so that the free end clears the table and
  every fixture; a part whose free end touches something during the turn pivots in the fingers or is knocked
  out. Turn in clear space, then approach the target from above.
- A short lift test validates the grip only for that motion. It does not show that the grip resists the load of
  a later tilt, turn, strike or push. Before or after a large reorientation, check the held object's actual pose
  again. With a thin or lightly held part, do the lift and the turn as separate moves.
- The object does what it does, not what the hand was commanded: after each tilt, turn or push look at the
  object's own angle and position. An object that rotates back or lags the hand is a failing grip, not an aiming
  error.
- The measured offset between the hand and the held object is stale after any slip, release, regrasp or contact.
  Measure it again before aiming with it.
- Drift of the held object that continues over successive moves is an unstable grip. Do not hide it with larger
  offsets or more height: regrasp while there are still steps for it, deeper or nearer the working end, and only
  with the part supported by the table or the target.
- A thin part is closed on fully. Stopping the jaws at an estimated width can leave no pinch at all.
- Close on a slender part with the centre of the pads at the height of the part's own centre line, measured
  where it lies, not at its top edge. A pinch above the centre line holds only with the fingertips: the part
  sags when the hand turns.
- While the part is engaged in the target, make no sideways correction: back out along the entry direction,
  re-align, enter again. Do not force a stalled part.
- After a tilt or an insertion, go back along the path that was clear before any sideways move.
- Do not build on something that moved: after each release, measure the support again before the next piece.
- Do not touch finished subgoals to repair a later one; change the grasp or the route of the piece in hand.
- A symmetric shape looks the same after part of a turn. An unchanged outline proves neither progress nor slip;
  use a feature that is not symmetric, or the object's height.
- "Inside" is judged against the surface around the opening. Seeing the part through the opening is neither a
  jam nor proof that it is in.
- A dropped part costs a full pickup again. When other subgoals are still open and the task does not fix the
  order, do those first and come back to the dropped part afterwards. When the order is fixed, the dropped
  part gets its one further attempt at once.
- Final approach to a resting object: open, centred above it, descend along the approach direction. Do not sweep
  in low from the side.
- After opening, back out along the approach direction before any sideways move.
- When the two hands are close, keep clear of the other arm's wrist camera and forearm, not only its fingertips.
- Moving the idle arm for a view is robot motion: it costs steps and can block the working arm. After two failed
  attempts, keep the view you have.
- Images can mislead about height and contact. Decide clearance, contact and "inside" from a measurement or a
  second view.
- When a stage has used twice its demonstration steps without the evidence it should produce, change the method
  instead of refining the same failed approach.
- A completion condition that is a number is met only when your measurement clears it by more than the
  measurement's own error. A value at the threshold is not done: continue while steps remain.
- When the task text states an amount (how deep, how high, how far, how many), do somewhat more than the
  stated amount, not exactly that amount: if it asks for a depth, go a little deeper; if it asks for a rise,
  rise a little higher. Your own estimate can be off, and the amount may be judged from a different reference
  than the one you assume. Use the amount the demonstrations reach as the guide for how much more, and put
  the extra into the step budget from the start.
- In a series of repeated grasps, only a full-size grasp counts toward the demonstrated total. If one advances
  the part clearly less than the others, or moves it back, do not answer with more small ones: compare your
  grasp with the demonstrations' (where on the part, how far the jaws close, how far the hand turns or travels
  per grasp, that the jaws are open before the hand goes back) and correct that, then continue the count.
- A repeated action that advances less per cycle than the demonstrations is losing the budget. Compare after the
  first two cycles and change the cycle (longer stroke, firmer or better-placed grip) instead of adding cycles.
- A small or thin part is lost most often when it changes hands or when the hand turns. Keep both hands still
  from the receiver's close until the giver has opened and backed out, and confirm the part in the receiving
  hand before moving it.
- Do not end the episode yourself while any subgoal can still be advanced; a partial result scores. The
  episode ends on its own.
- Move a held part at the pace and in the number of parts the summary gives for that part of the hold. Give each
  such motion a duration close to the demonstrated steps; if the controller reports more steps than that, keep it
  as one motion and do not add pauses.
- A contact stroke is one move of the demonstrated length at the demonstrated pace once the part is aligned. A
  probe of a few millimetres followed by a stop is not what the demonstrations do.
- Make each contact arrive the way the demonstrations do. Where they arrive at rest, arrive at rest; where
  they arrive slowly and keep pushing, do that. Where they arrive still moving (a strike, for example), an
  ordinary move will not do it, because it slows down and stops at its target: use the move that keeps its
  speed to the end (the controller's option for it), put its target a little beyond the point of contact, and
  make its last part straight along the contact direction without turning the hand. The speed to reproduce is
  the peak of the demonstrated approach, not its last step. It is the hand's speed; what has to arrive is the
  working end of what you hold, and it can lag the hand: give the move at least the demonstrated length and
  take the fast end of the demonstrated range, not its median.
- A grip is known only for the grasp that made it. After a held object has changed hands, been set down and
  picked up again, or shifted in the jaws, check the new grip in a close view and with a short quick move in
  the air before any contact that loads it; if the object sags or turns, grip again first. Changing hands in
  the middle of a series costs many steps: plan before the first grasp which hand reaches which targets, and
  change hands only where the demonstrations do or where the holding arm cannot reach.
- When the scene changes without you, wait with stationary waits and do not move early. If what happens during
  the wait matters (an order, which object passed, when something arrives), record the wait with
  watch_every_steps at an interval short enough to catch each change, and go on with further recorded waits
  until the event the summary names has happened.
- Write a fact that will stop being visible into your memory in the round you see it, exact enough to act on
  later (order, positions, colours, counts), and save a crop of it. Later compare what you see with that crop,
  not with your description of it.
- For an object that moves, measure its position in two frames with known steps to get its speed and direction,
  and aim where it will be when the jaws close: your move and the close take steps during which it keeps
  moving. Prefer waiting at the place where the demonstrations close and timing the close.
- Waiting costs steps. Take the demonstrated length of a wait as what to expect, and keep the steps the
  remaining stages need.
- Before you act on something a measuring tool returned, look at a crop of what it found and confirm that it is
  the object you mean. The scene can hold similar objects and objects that have nothing to do with the task.
  When several candidates come back, list them all with position and appearance and choose by what the task
  text says. Read a small feature (a digit, a mark, a pattern, which end is which) from a full-resolution crop,
  not from the whole image.
- The demonstrations shown in detail were chosen by how alike their first image looks, which says little when
  background, lighting or the order of the objects differ. Once you have measured where the objects are in this
  episode, find in all_demos.csv the demonstrations whose grasp points lie nearest to them, and take the choice
  of arm and the approach from those.
- A thin thing lying flat on a surface, and a thing that moves, give little or no depth of their own. Locate
  their features by intersecting the viewing ray with the surface they lie on, and close at the height at which
  the demonstrations close.
- A thing that changes shape has no pose to measure once and trust. Locate the feature you will take in the
  present image each time before you take it, and after every step look at the outline again before the next
  one. Judge a step by the outline and by which edges line up, not by where the hand went.
- Moving one part of a thing that changes shape moves the others. Move it at the demonstrated pace, keep the
  spacing of two hands as demonstrated, lay it down and open before you withdraw, and withdraw straight up.
- Take the object where the demonstrations take it relative to its middle and as deep. During a turn larger
  than about a third of the demonstrated whole turn, look once at the held object when that third is done: if
  it has turned or slid in the pads, set it down supported and take it again before going on. Do not turn a
  held object further, or with fewer supports, than the demonstrations do.
- The controller keeps the arms clear of each other and of the table. It does not know the object in your hand
  or the things standing on the table. You keep those apart: bring the held object to the demonstrated staging
  pose first and move it from there along the demonstrated entry line; check the object's whole length against
  the things around the target, not the fingertips.
- Near things that are already in place, the arm leaves the way the demonstrations leave and as far, before it
  turns or swings anywhere else. A wide swing of the arm next to a finished subgoal knocks it down.
- Keep to the give-up lines of the summary. When a subgoal passes its line, leave it and start the next one; an
  object that has fallen where the hand cannot come down on it from above is left there. A subgoal that has
  failed once and whose object is still within reach from above is tried once more, with a changed grasp or
  approach, before you leave it; a second failure ends it.
  When the task fixes the order of the subgoals, the give-up lines do not apply: do not leave the current
  step for a later one. Past the line, change the method (another arm, approach direction or grasp point) and
  keep working on the current step until it is done or the episode ends.
- For something that leaves the held thing, aim the place where it lands, not the opening it leaves from, at
  the middle of the receiving opening, using the landing distance from the summary, and correct by moving the
  hand sideways while it flows. Keep the held thing and the hand off the receiving thing: a light container
  that is touched tips over. Reach the tilt at which it first comes out at the demonstrated rate, not in many
  small steps with stops.
- Start every target from the hand orientation the demonstrations use at that place. When a move is rejected as
  not reachable, do not send the same pose again with small changes: go back to the demonstrated orientation
  for that stage, or reach the place through the demonstrated staging pose.
- Hold with the command the demonstrations hold with. When they close fully and let the object stop the jaws,
  command `close`; do not stop the jaws at a width you estimated from the object's size. Use `width` to
  preshape before a grasp and to let go gradually, not to hold.
- After every close and before the lift, look at the wrist view and compare it with the demonstrated view at
  "just closed": the object must sit as deep between the pads as it does there. When only the fingertips hold
  it, open, go deeper or lower by the missing amount and close again; this costs a few steps, a slip later costs
  the subgoal. A short lift that succeeds does not clear a fingertip grasp for a turn or a long carry.
- When the demonstrated grasp pose is rejected as not reachable, do not replace it with a shallower grasp, a
  grasp nearer the edge or a grasp on another part. Reach the demonstrated pose another way: through the
  demonstrated staging pose, from the other side, or with the arm the nearest demonstrations use.
- After placing something into a slot, a holder or a stack, open and draw the hand back along the line it came
  in on until the fingertips are past the whole height of the placed thing, and only then turn or move
  sideways. A finger that turns while still beside the thing takes it along.
- When a contact motion moves the thing less far than in the demonstrations, or the thing stops at an edge,
  do not repeat the same stroke. Compare your stroke with the demonstrated one in speed at the edge, height,
  angle and where the tool meets the thing, and change the one that differs most; a stroke slower than the
  demonstrated one may not carry the thing over an edge at all.
- Before the finish, check the result item by item against two things: each line of the task text and of its
  scoring table, and the demonstrated last frame noted in the summary. Lay a crop of your item beside the
  demonstrated one and write down what differs (sticks out further, leans, not aligned, a hand not back). "It
  looks done" is not a check. Correct the difference that is cheapest to correct, then finish; a difference
  you cannot correct is reported as not done.

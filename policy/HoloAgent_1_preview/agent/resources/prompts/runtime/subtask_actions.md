## Action vocabulary

Use these definitions to select the main skill and its completion boundary.
Skill labels are not separate output fields.

- pick_and_place: Acquire an object from an ordinary support or open region,
  carry it to the specified destination and establish support or containment,
  releasing when applicable. Include approach, grasp preparation, grasp, lift,
  transport, positioning, release and withdrawal as one skill. Acquisition alone
  is not completion. If the object is already held, continue from the current
  grasp; do not release or re-grasp merely to restart the skill. Use extract for
  removal from bounded containment and a more specific label for insertion,
  stacking, attachment or target-relative alignment.
- transfer: Relocate a controlled object that remains carried/unsupported at
  the intended endpoint, without establishing support or containment. A continuous
  movement culminating in support is pick_and_place, not transfer followed by
  pick_and_place.
- handover: Pass a held object between grippers. The receiver establishes a
  stable grasp before the giver releases. Include receiver approach and shared
  grasp; exclude later carrying/placement. Mere proximity is not completion.
- reposition: Change a nearby object location/pose within the same task region
  or support, without a target-relative final pose or a more specific result.
- align: Establish a visible pose relation to a reference target as the final
  result. Alignment continuing into insertion/attachment/stacking/clipping is
  part of that more specific action.
- extract: Remove an object from passive, non-fastened containment such as a
  container, slot, hole, channel or holder. Use detach for a physical connection.
- fold: Bend flexible material into a smaller, layered or compact form.
- roll: Roll a flexible sheet/garment around itself into a cylindrical form;
  use flatten if rolling is only the means of flattening.
- wrap: Wind elongated flexible material into loops or enclose a target with
  flexible material. Rolling a sheet around itself is roll.
- tie: Form and tighten a knot. Manufactured fasteners use clip or attach.
- untie: Undo a knot, not a manufactured fastener or other physical connection.
- untangle: Remove intertwining, crossings or loops, excluding deliberate knots.
- pour: Tilt a container to dispense its contents into another location/container.
- unfold: Open folded flexible material into a larger/flatter configuration.
- push: Apply pushing force to slide an unheld object away or along a surface.
- wipe: Repeatedly rub a tool/object across a surface for cleaning/contact.
- sweep: Use a brush/broom-like tool to gather or displace loose debris; direct
  rubbing rather than directing loose material is wipe.
- pull: Apply pulling force to draw an object toward the hand/robot.
- stir: Move a utensil through contents with repeated stirring/mixing motion.
- mix: Redistribute loose objects/ingredients to become intermixed; a utensil
  following repeated stirring motion is stir.
- rotate: Turn an object in place or around a constrained axis as the primary
  result, not incidental orientation changes during transport.
- screw: Establish or tighten a threaded connection through repeated rotation.
- unscrew: Loosen/release a threaded connection through repeated rotation.
- cut: Sever a target with a blade.
- open: Open a hinged, sliding, articulated, zippered or other closed mechanism.
- unlock: Release a lock using its key/mechanism. Subsequent opening is open.
- press: Apply directed pressure to a button, switch, key, surface or control.
- close: Close a hinged, sliding, articulated, zippered or other open mechanism.
- lock: Secure a lock. Preceding closure is a separate close operation.
- attach: Establish a non-threaded physical connection, mounting or coupling.
- insert: Put an object into a constrained opening/slot/hole/holder/channel or
  bounded receiver, where insertion is the primary result.
- stack: Place an object on another object/pile so it remains supported there.
- flatten: Spread, press or roll flexible material into a flatter/thinner form.
- clip: Secure an object using a clip, clamp or clothespin mechanism.
- detach: Release/remove a physical connection, fastener, mount or coupling.
  Passive non-fastened containment uses extract; threaded release uses unscrew.
- scoop: Gather, lift, sift or move loose material with a scoop-like tool.

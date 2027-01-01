# 4. Seeing and measuring

There is no depth camera: 3-D positions come from the pictures and the camera models.

The tools:
- **Look.** `robot.look('all', tile=True)` puts the three cameras side by side in one picture.
  `robot.look('head', grid=True)` draws a pixel grid. To read a pixel or a detail, enlarge the region
  around it: `robot.look('head', crop=(x0, y0, x1, y1), zoom=3, grid=True)`. The grid's labels are still
  full-picture pixels, so pass what you read there as it is.
- **Find.** `robot.find('head', 'red cup')` returns what fits the words, best first. The words find by
  appearance: "left", "second" or "nearest" do not pick an instance - choose among the masks by
  their centroids, or point at the one you mean: `robot.find('head', at=(412, 233))`. A click can
  outline only a part of an object; the list then has the other outlines that the segmentation model
  (SAM3) offers there. Points (`labels` 1 on it, 0 not on it) or a `box` separate touching objects.
  Look at the outlines with `robot.look('head', masks=[m1, m2])` before acting on them.
- **Measure.** `robot.measure(mask)` (or words, or `('head', (x, y))`) finds the same object in the
  other cameras and intersects what they see. Words measure the best match and list the other
  matches as Masks. A single camera does not show how far along its line of sight an object is: with
  1 view the height is a guess, and so is the position along that line. A second view from another
  direction settles both where it shows the whole object, for example from a wrist camera brought above
  the object and pointed at it.
- **Check** a motion near objects before you commit to it: draw the target -
  `robot.look('head', marks=[('world', xyz, 'target')])` - or ask `robot.to_pixel(xyz, cam)`.

Good to know:
- Everything reads the CURRENT pictures, except a Mask: it stays with the picture it was found in. After
  anything moved, Masks, positions and pixels from before are stale (those of a wrist camera as soon as
  its arm moves). `robot.measure(thing)` looks for the object where it was last seen, or where a hand
  set it down, and measures it again.
- An arm hides from a camera what is behind and under it. What a gripper holds hides part of the view
  of its own wrist camera.
- A held object, or one partly hidden by the robot, measures badly, and not always with a ⚠. Where a
  held object is follows from the gripper that holds it.
- The ⚠ of a Thing says what its numbers rest on: `1 view (head): height guessed`, `height unknown` or
  `height from its earlier measurement`; `partly hidden: may reach up to ...`, a side that no camera
  sees past; `the cameras agree only roughly`, the outlines may belong to different objects.
- `on` / `on_z` say what an object rests on: `table`, `Thing#2` (stacked), `something at z 0.812` (no
  measured Thing), `held by left`. Hollow objects (bowls, cups) give their rim as `top`; `round` marks a
  round footprint.
- A mask is the best match for the words, not proof of identity: compare its score, place and size
  with what you expect of the object.
- `robot.to_world(cam, (x, y))` gives the point on the surface under a pixel: on the table top where
  the picture shows bare table, else matched between two cameras' pictures where the surface has
  texture, else on the measured object outlined there, else on the table top with a ⚠. The Spot says
  which; when the match and the outlined object disagree it warns and lists the other under `also:`. A
  thin flat object can pass for bare table: for a point on one, give its height as `z=`. `mm per pixel`
  is how far a one-pixel error moves the point. With `z=0.80` it is where the pixel's ray meets the plane
  z = 0.80 (use it when you know the height: a rim, a slot, the table at 0.765). With
  `pair=(cam2, (x2, y2))` - the same point seen in a second camera - it triangulates and reports how far
  apart the two rays pass: a wide gap means that the two pixels do not show the same point.
- `robot.image(cam)` gives the raw picture for your own analysis (colours, cv2).

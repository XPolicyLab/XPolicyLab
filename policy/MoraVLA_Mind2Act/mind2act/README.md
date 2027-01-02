# Mind2Act packet and control contract

- The client resets between episodes and sends one observation per 50 actions.
  Each packet contains `task`, `frequency=30`, `embodiment_type=robodojo`,
  three CHW RGB uint8 images and six joints plus one finger opening per arm.
- The adapter uses the first head image, available head images on the 1 Hz grid
  over 20 s, the three current views and at most 600 past states. Intermediate
  states are estimates from the nominal IK plan corrected at the next measured
  boundary. The current state always comes from the incoming packet.
- State openings use `clip((54*g - 10)/44, 0, 1)` before standardization.
  The two padded joints are excluded. Absolute gripper actions use their own
  scale and closing preload up to 3.5 mm. MeM retains the plan before preload
  and trajectory fitting.
- The action expert attends to the history directly. Camera-relative EEF XYZ
  and rotation deltas are composed with the measured TCP, converted to world
  coordinates and solved with bounded IK. Unreachable IK rows hold the previous
  arm target. The included X5A file contains only the six arm joint transforms
  and limits needed for kinematics.
- Clearance, release timing and Fit Adaptive operate on the policy side. The
  client receives 50 finite float32 joint14 rows in left-arm, left-grip,
  right-arm, right-grip order. It owns execution and the standard 4× interpolation.

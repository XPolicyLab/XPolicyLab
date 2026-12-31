# RoboDojo provenance

The episode adapter, camera compatibility and Direct controller derive from
uni-robot-agent (see the policy LICENSE). Robot-only forward kinematics in
`environment/kinematics.py` and decision validation in `action_binding.py`
adapt GPT-as-Policy commit `8f3d362b077d8efb77e2a7274d5b2c20e2243846`;
see `UPSTREAM_LICENSE`. Direct control uses native cuRobo v2 IK.

The SDK owns the simulator and grading. The policy uses the external HWM0
control helpers and model server from XPolicyLab PR #286.

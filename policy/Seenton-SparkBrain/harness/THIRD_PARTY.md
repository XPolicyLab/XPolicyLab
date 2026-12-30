# Source attribution

Harness integration base: `manifoldai-research/XPolicyLab`,
`policy/WorldScape_RSI/harness` at `7f298458feb524776ce31fbb8ed4ad75ee648494`.

XPolicyLab supplies the shared WebSocket service, image codecs and dimensions.
The launch scripts are based on its demo_policy adapter. The robot-specific
kinematics and camera calibration depend on public RoboDojo assets.
The cuRobo tree retains the original notices and Apache-2.0 license in
its LICENSE file. The exported adapter omits cuRobo's test suite.
The pinned SAM 3 implementation and
its model weights are obtained separately under their respective licenses.

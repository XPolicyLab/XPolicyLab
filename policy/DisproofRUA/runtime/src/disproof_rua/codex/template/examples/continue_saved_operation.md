# Continue with the same prepared data

An option when an operation is prepared in one Python script and selected in the
next. Files persist between scripts; local Python variables do not.

Saving the prepared batch lets the next script select the exact candidate that
was assessed. A model_index belongs to one generation. The saved candidate can
retain its most recent associated check and execution.

After observing the scene and selecting a visible body_box and seed:

```python
options = robot.propose_grasps(camera.frame, body_box, seed=seed,
    effector=effector, save_path="artifacts/grasp_01.json")
print(options["saved_path"])
for item in options["candidates"]:
    print(item["candidate_id"], item["source"], item["target"], item["screen"]["warnings"])
```

The box and seed use the same 0..1000 image coordinates. Object.extent is a tuple;
extent[0], extent[1], extent[2] give its three sizes. Candidate scores retain their
source-specific meaning and are not comparable across geometric/model sources.

After choosing selected_id from that file's list, a later script can use:

```python
from disproof_rua.robot.artifacts import load_grasp_candidate

chosen = load_grasp_candidate("artifacts/grasp_01.json", selected_id)
print(chosen["history"])
# If a new motion check helps this decision, associate its result explicitly:
# print(robot.check_motion(chosen["target"], via=[chosen["pregrasp"]],
#     opening=chosen["opening"], effector=effector, candidate=chosen))
print(robot.grasp_proposal(chosen, effector=effector))
```

This loads the original Poses and opening; it makes no new proposals. Each file
holds one batch with fixed IDs. A fresh generation uses a new filename. History
describes a past request, not a guarantee for a new path or the current scene.
Physical control commands may change state even when they fail; read-only calls,
including observe and check_motion, do not themselves invalidate records. Use
returned measurements and available images; another capture is an option when
the next decision needs it. The normal execution and holding checks still apply.

For comparison inside one script, load the batch once and reuse its values:

```python
from disproof_rua.robot.artifacts import load_grasp_candidates

candidates = load_grasp_candidates("artifacts/grasp_01.json")
for entry in candidates:
    print(entry["candidate_id"], entry["source"])
# Read entry["history"] for the candidates relevant to the current decision.
```

Only explicitly associated checks and grasp_proposal results update candidate
history. No extra model, observation, motion check or control runs on loading.
The latest check and execution are shown, with repeated identical results counted
within their recorded control context. Other requests remain in the receipt file
beside the batch. Saving and history are optional.

Other prepared public inputs can use the same ordinary file helpers:

```python
from disproof_rua.robot.artifacts import save_artifact, load_artifact

save_artifact("artifacts/transfer_01.json",
              {"carried": carried, "target": target, "via": via})
# In a later script in this same session:
prepared = load_artifact("artifacts/transfer_01.json")
```

Objects, Regions, Poses and tuples are restored as SDK values. This is useful for
the inputs of a motion check too. A saved check report records a past analysis;
it does not certify a future route. Camera images stay in snapshots, and a new
observation remains available whenever the current scene needs reassessment.

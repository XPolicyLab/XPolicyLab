"""GigaBrain-Harness: a language-model robot agent.

A language model controls the robot by writing Python cells that call methods of a ``robot`` object.  The cells execute inside
the policy process; each requested motion is converted into joint targets, which RoboDojo's evaluation client applies action by
action.

Packages:
  core     coordinate frames, the observation, facts of the scene
  arms     kinematics, joint solutions, paths, and the operator that carries motions out
  sight    cameras, the SAM3 client, the robot's outline in pictures, measuring objects
  calls    the ``robot.*`` calls (calls.assembly puts them together) and the software that answers the native ones
  cells    runs the model's cells in this process
  llm      the model client
  episode  the conversation, prompt, records and the loop of an episode
  server   XPolicyLab's side: policy host, action hand-over, RoboDojo session
"""

__version__ = "0.2.0"

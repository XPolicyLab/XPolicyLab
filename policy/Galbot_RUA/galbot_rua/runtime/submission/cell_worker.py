"""Persistent Python cell loop in the isolated worker."""

from pathlib import Path
import base64
import os
import socket
import sys

from galbot_rua.runtime.arms import ArmToolkit
from galbot_rua.runtime.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from robot_gateway import BackendProxy, _recv, _send


def main():
    sys.path.insert(0, "/workspace")
    control = socket.socket(fileno=int(sys.argv[1]))
    robot = RobodojoOfficialColourRobot(BackendProxy(socket.socket(fileno=int(sys.argv[2]))),
                                        primitives="no-vla")
    cell_timeout = float(os.environ.get("GALBOT_CELL_TIMEOUT_S", "180"))
    arm = ArmToolkit(robot, arm="cells", workspace=Path("/workspace"),
                     images="on-demand", feedback="pure", max_turns=None,
                     max_programs=None, program_timeout_s=cell_timeout if cell_timeout > 0 else None)
    while True:
        try:
            request = _recv(control)
        except EOFError:
            return
        if request["name"] == "spec":
            _send(control, {"spec": arm.get_tools_spec()})
        elif request["name"] in ("python", "finish"):
            result = arm.execute_tool(request["name"], request["arguments"])
            _send(control, {"result": result.result,
                            "images": [base64.b64encode(image).decode("ascii") for image in result.images]})
        else:
            raise ValueError(f"Unexpected Python worker operation: {request['name']!r}")


if __name__ == "__main__":
    main()

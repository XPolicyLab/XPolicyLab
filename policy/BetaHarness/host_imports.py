"""Bind the policy interpreter to the XPolicyLab tree that owns this deployment."""
import importlib
import importlib.util
import inspect
from pathlib import Path
import sys


def bind_host(policy_dir):
    root = policy_dir.parents[1].resolve(strict=True)
    policy = policy_dir.resolve(strict=True)

    def local(relative):
        path = (root / relative).resolve(strict=True)
        allowed_root = policy if relative.is_relative_to("policy/BetaHarness") else root
        if not path.is_relative_to(allowed_root):
            raise ImportError(f"XPolicyLab source outside deployment: {relative}")
        return path

    from host_check import check_host
    check_host(root)

    def audit():
        for name, module in tuple(sys.modules.items()):
            top, *parts = name.split(".")
            if top not in ("XPolicyLab", "client_server"):
                continue
            relative = Path(*parts) if top == "XPolicyLab" else Path(top, *parts)
            source = getattr(module, "__file__", None)
            package_paths = getattr(module, "__path__", None)
            if package_paths is not None:
                expected = local(relative)
                if [Path(p).resolve() for p in package_paths] != [expected]:
                    raise ImportError(f"foreign XPolicyLab search path: {name}")
                filename = Path("XPolicyLab.py") if name == "XPolicyLab" else relative / "__init__.py"
            else:
                filename = relative.with_suffix(".py")
            if source is None and package_paths is not None and name != "XPolicyLab":
                continue  # Official namespace package, confined above.
            if source is None or Path(source).resolve() != local(filename):
                raise ImportError(f"foreign XPolicyLab module: {name}")

    audit()
    # XPolicyLab.py is the upstream module-as-package loader. Loading by filename
    # avoids fallback to a different root supplied by an installed .pth file.
    for name, filename, directory in (
        ("XPolicyLab", Path("XPolicyLab.py"), root),
        ("client_server", Path("client_server/__init__.py"), local(Path("client_server"))),
    ):
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, local(filename),
                                                         submodule_search_locations=[str(directory)])
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)

    model = importlib.import_module("XPolicyLab.policy.BetaHarness.model")
    data = importlib.import_module("XPolicyLab.utils.process_data")
    server = importlib.import_module("client_server.ws.model_server")
    audit()
    for obj, expected in ((model.Model, policy/"model.py"),
                          (data.get_robot_action_dim_info, local(Path("utils/process_data.py"))),
                          (server.PolicyServer, local(Path("client_server/ws/model_server.py")))):
        if Path(inspect.getfile(obj)).resolve() != expected.resolve():
            raise ImportError(f"foreign implementation: {obj.__qualname__}")
    return model.Model, server.PolicyServer, server.PolicyServerConfig

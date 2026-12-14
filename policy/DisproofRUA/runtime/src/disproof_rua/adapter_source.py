"""Private Python source snapshots for external adapter packages."""
import hashlib
from pathlib import Path
import shutil


def adapter_package_root(entry: Path) -> Path | None:
    """Find the outermost regular Python package containing the entry file."""
    package = None
    for directory in entry.parents:
        if not (directory / '__init__.py').is_file():
            break
        package = directory
    return package


def _python_sources(package: Path) -> list[Path]:
    return sorted(path for path in package.rglob('*.py')
                  if path.is_file() and '__pycache__' not in path.relative_to(package).parts)


def adapter_package_hashes(package: Path | None) -> dict[str, str]:
    if package is None:
        return {}
    return {path.relative_to(package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in _python_sources(package)}


def copy_adapter_package(package: Path, destination: Path) -> None:
    destination.mkdir()
    for path in _python_sources(package):
        target = destination / path.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

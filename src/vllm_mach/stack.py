# SPDX-License-Identifier: Apache-2.0
"""CPU-only version contract shared by runtime profiles and build tooling."""
import ast
import importlib.util
import json
import re
import subprocess
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote, urlsplit

from packaging.version import InvalidVersion, Version

MACH_VERSION = "0.4.0"
SUPPORTED_VLLM = ("0.33.0", "0.34.0")
_VLLM_BASE_COMMITS = {
    "0.33.0": "4ba787ec9959e566d3b587a796dff07673324da5",
    "0.34.0": "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
}
_VLLM_GIT_LOCAL = re.compile(r"g([0-9a-f]{7,40})(?:\.[a-z0-9.]+)?\Z")
_PACKAGES_033 = {
    "vllm": "0.33.0", "torch": "2.14.0", "triton": "3.8.0",
    "flashinfer-python": "0.7.2.post1", "flashinfer-cubin": "0.7.2.post1",
    "nvidia-cutlass-dsl": "4.8.0", "cuda-bindings": "13.4.4",
}
_PACKAGES_034 = {
    **_PACKAGES_033, "vllm": "0.34.0",
    "flashinfer-python": "0.7.3", "flashinfer-cubin": "0.7.3",
    "cuda-bindings": "13.5.0",
}


def _vllm_package_dir():
    try:
        spec = importlib.util.find_spec("vllm")
        return Path(spec.origin).resolve().parent if spec and spec.origin else None
    except (ImportError, ValueError, OSError):
        return None


def _has_vllm_base_marker(release):
    """Accept the explicit marker installed by the matching source overlay."""
    package_dir = _vllm_package_dir()
    if package_dir is None:
        return False
    try:
        tree = ast.parse((package_dir / "_sm120_release_base.py").read_text())
        values = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        }
    except (OSError, SyntaxError, ValueError, TypeError):
        return False
    return (values.get("BASE_RELEASE") == release
            and values.get("BASE_COMMIT") == _VLLM_BASE_COMMITS[release])


@lru_cache(maxsize=8)
def _editable_vllm_has_base(release, version_commit):
    """Verify an editable checkout's baseline and recorded commit without network."""
    try:
        direct_url = json.loads(metadata.distribution("vllm").read_text("direct_url.json") or "{}")
        url = urlsplit(direct_url.get("url", ""))
        if not direct_url.get("dir_info", {}).get("editable") or url.scheme != "file" or url.netloc not in ("", "localhost"):
            return False
        root = Path(unquote(url.path)).resolve()
        if _vllm_package_dir() != root / "vllm":
            return False

        def git(*args):
            return subprocess.run(
                ["git", "-C", str(root), *args], check=True,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=3,
            ).stdout.strip()

        if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
            return False
        base_commit = _VLLM_BASE_COMMITS[release]
        if git("rev-parse", f"refs/tags/v{release}^{{commit}}") != base_commit:
            return False
        if not git("describe", "--tags", "--first-parent", "--long", "--match", "v[0-9]*", "HEAD").startswith(f"v{release}-"):
            return False
        git("merge-base", "--is-ancestor", base_commit, version_commit)
        git("merge-base", "--is-ancestor", version_commit, "HEAD")
        return True
    except (metadata.PackageNotFoundError, OSError, ValueError, TypeError,
            subprocess.SubprocessError):
        return False


def resolve_vllm_release(found):
    """Map a verified optimized build to its supported compatibility release."""
    public = found.split("+", 1)[0]
    if public in SUPPORTED_VLLM:
        return public
    try:
        parsed = Version(found)
    except InvalidVersion:
        return public
    if parsed.release[:2] not in ((0, 33), (0, 34)) or not parsed.is_devrelease or parsed.local is None:
        return public
    release = f"{parsed.release[0]}.{parsed.release[1]}.0"
    match = _VLLM_GIT_LOCAL.fullmatch(parsed.local)
    if match and (_has_vllm_base_marker(release) or _editable_vllm_has_base(release, match.group(1))):
        return release
    return public


def packages_for_vllm(release):
    if release == "0.33.0":
        return _PACKAGES_033.copy()
    if release == "0.34.0":
        return _PACKAGES_034.copy()
    raise RuntimeError(f"Unsupported vLLM version {release}. Supported versions: {', '.join(SUPPORTED_VLLM)}")


try:
    _installed_vllm = resolve_vllm_release(metadata.version("vllm"))
except metadata.PackageNotFoundError:
    # Offline source inspection and native wheel builds can run before vLLM is installed.
    _installed_vllm = "0.33.0"

# An unrelated vLLM installation can discover the plugin and decline registration.
BASE_PACKAGES = packages_for_vllm(_installed_vllm) if _installed_vllm in SUPPORTED_VLLM else _PACKAGES_033.copy()


def profile_directory(root, vllm_version=None):
    """Return the pinned overlay files for the selected upstream release."""
    release = _installed_vllm if vllm_version is None else resolve_vllm_release(vllm_version)
    if release == "0.33.0":
        return root
    if release == "0.34.0":
        return root / "v034"
    raise RuntimeError(f"Unsupported vLLM version {release}. Supported versions: {', '.join(SUPPORTED_VLLM)}")


TORCH_BUILD = "2.14.0+cu130"
BUILD_PACKAGES = {"cmake": "4.1.0", "b12x": "1.5.1"}
NATIVE_VERSION = "0.3.2"
NATIVE_EXTENSIONS = {
    "vllm-mach-ar-norm": "0.2.0",
    "vllm-mach-owner-prefill": "0.2.0",
    "vllm-mach-lossless-prefill": "0.2.0",
    "vllm-mach-block-fp8": "0.2.0",
    "vllm-mach-fp8-activation": "0.2.0",
}
CACHE_NAMESPACE = f"mach-{MACH_VERSION}-vllm{BASE_PACKAGES['vllm']}-torch{TORCH_BUILD}"


def require_version(name, found, expected):
    """Keep Torch's build suffix: CPU/other-CUDA wheels are not this ABI."""
    target = TORCH_BUILD if name == "torch" else expected
    if name == "torch":
        actual = found
    elif name == "vllm":
        actual = resolve_vllm_release(found)
    else:
        actual = found.split("+", 1)[0]
    if actual != target:
        raise RuntimeError(f"Mach requires {name}=={target}; found {found}")
    return found


def _installed_torch_build():
    """Read the wheel's generated identity without loading libtorch or CUDA."""
    source = metadata.distribution("torch").locate_file("torch/version.py")
    for node in ast.parse(source.read_text()).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and
                isinstance(node.targets[0], ast.Name) and node.targets[0].id == "__version__"):
            return ast.literal_eval(node.value)
    raise RuntimeError("Torch wheel has no generated build identity")


def check_versions(packages, *, lookup=None):
    lookup = metadata.version if lookup is None else lookup
    actual = {}
    for name, expected in packages.items():
        try:
            found = lookup(name)
        except metadata.PackageNotFoundError as exc:
            target = TORCH_BUILD if name == "torch" else expected
            raise RuntimeError(f"Mach requires installed {name}=={target}") from exc
        if name == "torch" and found == _PACKAGES_034["torch"] and _installed_vllm == "0.34.0":
            # The upstream 0.34 wheel's METADATA omits the cu130 suffix.
            found = _installed_torch_build()
        actual[name] = require_version(name, found, expected)
    return actual

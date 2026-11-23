"""Version selection and ABI gates must remain independent of CUDA imports."""
import os
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from packaging.requirements import Requirement

from vllm_mach import stack


@pytest.mark.parametrize("found,expected", [
    ("0.33.0", "0.33.0"),
    ("0.33.0+cu130", "0.33.0"),
    ("0.34.0", "0.34.0"),
    ("0.34.0+opt.g1234567", "0.34.0"),
    ("0.35.0", "0.35.0"),
])
def test_release_resolution_preserves_supported_stable_versions(found, expected):
    assert stack.resolve_vllm_release(found) == expected


def test_distribution_requirement_keeps_033_and_excludes_035():
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    requirement = next(Requirement(x) for x in project["project"]["dependencies"]
                       if Requirement(x).name == "vllm")
    for version in ("0.33.0", "0.33.1.dev2+g8eed5bbbb0", "0.34.0",
                    "0.34.2.dev37+gabcdef012345"):
        assert requirement.specifier.contains(version)
    for version in ("0.35.0", "0.35.0.dev1+gabcdef012345"):
        assert not requirement.specifier.contains(version)


@pytest.mark.parametrize("release,version,profile", [
    ("0.33.0", "0.33.1.dev2+g8eed5bbbb0", ""),
    ("0.34.0", "0.34.1.dev1+g1c2496f32", "v034"),
])
def test_optimized_vllm_marker_selects_matching_release(
    monkeypatch, tmp_path, release, version, profile
):
    marker = tmp_path / "_sm120_release_base.py"
    monkeypatch.setattr(stack, "_vllm_package_dir", lambda: tmp_path)
    monkeypatch.setattr(stack, "_editable_vllm_has_base", lambda *_: False)
    assert stack.resolve_vllm_release(version) == version.split("+")[0]
    marker.write_text(
        f'BASE_RELEASE = "{release}"\n'
        f'BASE_COMMIT = "{stack._VLLM_BASE_COMMITS[release]}"\n'
    )
    assert stack.resolve_vllm_release(version) == release
    assert stack.resolve_vllm_release(f"{release[:4]}.2.dev37+gabcdef012345") == release
    assert stack.require_version("vllm", version, release) == version
    assert stack.profile_directory(tmp_path, version) == tmp_path / profile
    other_series = "0.34" if release == "0.33.0" else "0.33"
    for other in (f"{other_series}.1.dev1+g1c2496f32", "0.35.0",
                  "0.35.0.dev1+g1c2496f32", f"{release[:4]}.1.dev1"):
        assert stack.resolve_vllm_release(other) != release
    marker.write_text(f'BASE_RELEASE = "{release}"\nBASE_COMMIT = "wrong"\n')
    assert stack.resolve_vllm_release(version) == version.split("+")[0]


@pytest.mark.parametrize("release", ["0.33.0", "0.34.0"])
def test_optimized_editable_vllm_proves_tag_and_commit(monkeypatch, tmp_path, release):
    root = tmp_path / "vllm-source"
    root.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(root), *args], check=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True,
        ).stdout.strip()

    git("init", "-q")
    (root / "vllm").mkdir()
    (root / "vllm/__init__.py").write_text("")
    git("add", "vllm/__init__.py")
    git("-c", "user.name=Mach test", "-c", "user.email=mach@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    git("tag", f"v{release}")
    (root / "vllm/__init__.py").write_text("# optimization\n")
    git("add", "vllm/__init__.py")
    git("-c", "user.name=Mach test", "-c", "user.email=mach@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "optimization")
    commit = git("rev-parse", "--short=10", "HEAD")
    direct = json.dumps({"url": root.as_uri(), "dir_info": {"editable": True}})
    monkeypatch.setitem(stack._VLLM_BASE_COMMITS, release, base)
    monkeypatch.setattr(stack, "_vllm_package_dir", lambda: root / "vllm")
    monkeypatch.setattr(stack.metadata, "distribution", lambda _: SimpleNamespace(
        read_text=lambda name: direct if name == "direct_url.json" else None
    ))
    stack._editable_vllm_has_base.cache_clear()
    dev_version = f"{release[:4]}.1"
    assert stack.resolve_vllm_release(f"{dev_version}.dev1+g{commit}") == release
    (root / "vllm/__init__.py").write_text("# another optimization\n")
    git("add", "vllm/__init__.py")
    git("-c", "user.name=Mach test", "-c", "user.email=mach@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "next optimization")
    new_commit = git("rev-parse", "--short=10", "HEAD")
    stack._editable_vllm_has_base.cache_clear()
    assert stack.resolve_vllm_release(f"{dev_version}.dev2+g{new_commit}") == release
    assert stack.resolve_vllm_release(f"{dev_version}.dev1+g{commit}") == release
    stack._editable_vllm_has_base.cache_clear()
    assert stack.resolve_vllm_release(f"{dev_version}.dev1+gdeadbeef") == f"{dev_version}.dev1"
    git("tag", "v0.35.0")
    stack._editable_vllm_has_base.cache_clear()
    assert stack.resolve_vllm_release(f"{dev_version}.dev2+g{new_commit}") == f"{dev_version}.dev2"
    git("tag", "-d", "v0.35.0")
    git("tag", f"v{dev_version}")
    stack._editable_vllm_has_base.cache_clear()
    assert stack.resolve_vllm_release(f"{dev_version}.dev2+g{new_commit}") == f"{dev_version}.dev2"


@pytest.mark.parametrize("release,dev", [
    ("0.33.0", "0.33.1.dev2+g8eed5bbbb0"),
    ("0.34.0", "0.34.1.dev1+g1c2496f32"),
])
def test_plugin_accepts_only_verified_optimized_build(monkeypatch, release, dev):
    from vllm_mach import plugin

    packages = stack.packages_for_vllm(release)
    versions = {**packages, "vllm": dev, "torch": stack.TORCH_BUILD}
    monkeypatch.setenv("VLLM_PLUGINS", "mach")
    monkeypatch.setattr(plugin, "version", versions.__getitem__)
    monkeypatch.setattr(plugin, "BASE_PACKAGES", packages)
    monkeypatch.setattr(stack, "_has_vllm_base_marker", lambda found: found == release)
    dense = Mock(return_value=False)
    monkeypatch.setattr(plugin, "register_dense_kernel", dense)
    plugin.register()
    dense.assert_called_once()
    monkeypatch.setattr(stack, "_has_vllm_base_marker", lambda _: False)
    monkeypatch.setattr(stack, "_editable_vllm_has_base", lambda *_: False)
    with pytest.raises(RuntimeError, match="Explicit Mach"):
        plugin.register()


@pytest.mark.parametrize("release", stack.SUPPORTED_VLLM)
@pytest.mark.parametrize("two_b", [False, True])
def test_mxfp8_launchers_select_the_release_runner_flag(tmp_path, release, two_b):
    from vllm_mach.mxfp8 import install, serve
    from vllm_mach.mxfp8.two_b import serve as serve_2b

    manifest = install.load_manifest(stack.profile_directory(install.DATA, release))
    key = "VLLM_USE_V2_MODEL_RUNNER"
    with patch.object(install, "load_manifest", return_value=manifest), patch.dict(os.environ, {key: "0"}):
        settings = (serve_2b if two_b else serve).configure_environment(tmp_path)
        expected = "1" if release == "0.33.0" else None
        assert settings.get(key) == os.environ.get(key) == expected


@pytest.mark.parametrize("release,flashinfer,shared", [
    ("0.33.0", "0.7.2.post1", "common-vllm033.patch"),
    ("0.34.0", "0.7.3", "common-vllm034.patch"),
])
def test_release_selects_three_consistent_source_overlays(release, flashinfer, shared):
    from vllm_mach.fp8 import install as block
    from vllm_mach.mxfp6 import install as native
    from vllm_mach.mxfp8 import install as mx

    expected = stack.packages_for_vllm(release)
    assert expected["flashinfer-python"] == expected["flashinfer-cubin"] == flashinfer
    native_manifest = native.load_manifest(stack.profile_directory(native.PROFILE, release))
    assert native_manifest["vllm"] == release
    common = native_manifest["namespaces"]["vllm"]["shared_patch"]
    assert common["name"] == shared
    for module in (mx, block):
        manifest = module.load_manifest(stack.profile_directory(module.DATA, release))
        assert manifest["packages"]["vllm"] == release
        assert manifest["packages"]["flashinfer-python"] == flashinfer
        assert manifest["shared_patch"]["name"] == shared
        assert manifest["shared_patch"]["sha256"] == common["sha256"]


def test_target_stack_and_exact_torch_build():
    versions = {**stack.BASE_PACKAGES, "torch": stack.TORCH_BUILD}
    assert stack.check_versions(stack.BASE_PACKAGES, lookup=versions.__getitem__) == versions
    for wrong in ("2.14.0", "2.14.0+cpu", "2.14.0+cu128", "2.13.0+cu130"):
        with pytest.raises(RuntimeError, match="torch==2.14.0\\+cu130"):
            stack.require_version("torch", wrong, stack.BASE_PACKAGES["torch"])
    assert stack.BUILD_PACKAGES["b12x"] == "1.5.1"
    assert stack.NATIVE_VERSION == "0.3.2"


def test_plugin_unselected_mismatch_skips_and_explicit_mismatch_rejects():
    from vllm_mach import plugin
    with patch.dict(os.environ, {}, clear=True), patch.object(plugin, "version", return_value="0.29.0"), \
            patch.object(plugin, "register_dense_kernel") as dense:
        plugin.register()
        dense.assert_not_called()
        for env in ({"VLLM_PLUGINS": "mach"}, {"VLLM_MACH_PROFILE": "selected"},
                    {"VLLM_MACH_NATIVE_MXFP8": "1"}):
            with patch.dict(os.environ, env), pytest.raises(RuntimeError, match="Explicit Mach"):
                plugin.register()
        dense.assert_not_called()


def test_explicit_plugin_checks_torch_abi_before_hooks_or_cuda():
    from vllm_mach import plugin
    versions = {**stack.BASE_PACKAGES, "torch": "2.14.0+cpu"}
    with patch.dict(os.environ, {"VLLM_PLUGINS": "mach"}, clear=True), \
            patch.object(plugin, "version", side_effect=versions.__getitem__), \
            patch.object(plugin, "register_dense_kernel") as dense:
        with pytest.raises(RuntimeError, match="torch=="):
            plugin.register()
        dense.assert_not_called()


@pytest.mark.parametrize("has_python_api", [False, True])
def test_compact_moe_plugin_rejects_old_native_before_registering(monkeypatch, has_python_api):
    from vllm_mach import plugin

    versions = {**stack.BASE_PACKAGES, "torch": stack.TORCH_BUILD}
    monkeypatch.setenv("VLLM_MACH_MOE_HIGH_M_COMPACT", "1")
    monkeypatch.setattr(plugin, "version", versions.__getitem__)
    register_dense = Mock()
    monkeypatch.setattr(plugin, "register_dense_kernel", register_dense)
    load_native = Mock()
    native = SimpleNamespace(load_library=load_native)
    if has_python_api:
        native.qwen35_compact_gemm_out = Mock()
    monkeypatch.setitem(sys.modules, "mxfp6", native)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(ops=SimpleNamespace(mxfp6=object())))

    with pytest.raises(RuntimeError, match="requires the native qwen35_compact_gemm_out"):
        plugin.register()
    assert load_native.call_count == int(has_python_api)
    register_dense.assert_not_called()

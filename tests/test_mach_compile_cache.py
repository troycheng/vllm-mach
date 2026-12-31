"""Mach's graph-changing settings must participate in vLLM's AOT lookup."""
import logging
import os

import pytest


@pytest.mark.parametrize("dense_enabled", [False, True])
def test_compile_factors_preserve_existing_model_defaults(monkeypatch, dense_enabled):
    from vllm import envs
    from vllm_mach.plugin import register_compile_factors

    names = ("VLLM_MACH_GDN_PERSISTENT", "VLLM_MACH_GDN_BA_OVERLAP")
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    for name in names:
        monkeypatch.delenv(name, raising=False)
    getters = {name: envs.environment_variables[name] for name in names}
    envs.set_mach_dense_defaults(dense_enabled)
    try:
        register_compile_factors()
        for name in names:
            assert envs.environment_variables[name] is getters[name]
            assert getattr(envs, name) is dense_enabled
            monkeypatch.setenv(name, "0")
            assert getattr(envs, name) is False
            monkeypatch.setenv(name, "1")
            assert getattr(envs, name) is True
            monkeypatch.delenv(name)
            assert getattr(envs, name) is dense_enabled
    finally:
        envs.set_mach_dense_defaults(False)


def test_compile_factors_preserve_other_existing_boolean_getters(monkeypatch):
    from vllm import envs
    from vllm_mach.plugin import register_compile_factors

    name = "VLLM_MACH_MXFP8_NORM_QUANT"
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    monkeypatch.setenv(name, "0")
    # Model a custom runner that defines a typed getter before Mach loads.
    def getter():
        return os.environ.get(name, "0") == "1"

    monkeypatch.setitem(envs.environment_variables, name, getter)
    register_compile_factors()
    assert envs.environment_variables[name] is getter
    assert getattr(envs, name) is False
    monkeypatch.setenv(name, "1")
    assert getattr(envs, name) is True


@pytest.mark.parametrize('name,value', [
    ('VLLM_MACH_FUSED_GEMMA_NORM', '0'),
    ('VLLM_MACH_MXFP8_BACKEND', 'flashinfer'),
    ('VLLM_MACH_MXFP8_FUSED_MLP', '0'),
    ('VLLM_MACH_MXFP8_NORM_QUANT', '1'),
    ('VLLM_MACH_MXFP8_PDL', '1'),
    ('VLLM_MACH_GDN_TP1', '1'),
    ('VLLM_MACH_GDN_PERSISTENT', '1'),
    ('VLLM_MACH_GDN_BA_OVERLAP', '1'),
])
def test_compile_factors_include_adapter_switches(monkeypatch, name, value):
    from vllm import envs

    from vllm_mach.plugin import register_compile_factors

    monkeypatch.setattr(envs, 'environment_variables', dict(envs.environment_variables))
    monkeypatch.delenv(name, raising=False)
    register_compile_factors()
    before = envs.compile_factors()
    monkeypatch.setenv(name, value)
    after = envs.compile_factors()
    if name in before:
        assert before[name] != after[name]
    assert after[name] == envs.environment_variables[name]()
    assert len(after['VLLM_MACH_CODE_HASH']) == 64
    assert before['VLLM_MACH_CODE_HASH'] == after['VLLM_MACH_CODE_HASH']


def test_compile_factors_follow_compact_moe_toggle(monkeypatch):
    from vllm import envs

    from vllm_mach.plugin import register_compile_factors

    name = "VLLM_MACH_MOE_HIGH_M_COMPACT"
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    monkeypatch.delenv(name, raising=False)
    register_compile_factors()
    default = envs.compile_factors()
    assert default[name] == "0"

    monkeypatch.setenv(name, "1")
    assert envs.compile_factors()[name] == "1"
    register_compile_factors()
    assert envs.compile_factors()[name] == "1"

    monkeypatch.setenv(name, "0")
    register_compile_factors()
    assert envs.compile_factors() == default
    monkeypatch.delenv(name)
    assert envs.compile_factors() == default


def test_standalone_native_keeps_main_kernel_selection(monkeypatch):
    """Generic registration must not shadow the standalone FlashInfer adapter."""
    from types import SimpleNamespace
    from vllm_mach import mxfp6

    imports = []
    def load(name):
        imports.append(name)
        assert name == 'vllm_mach.mxfp6.dense'
        return SimpleNamespace(register_dense_kernel=lambda: True)

    monkeypatch.setenv('VLLM_MACH_NATIVE_MXFP8', '1')
    monkeypatch.setattr(mxfp6, '_optional_runtime_is_installed', lambda: True)
    monkeypatch.setattr(mxfp6, 'importlib', SimpleNamespace(import_module=load))
    assert mxfp6.register_dense_kernel()
    assert imports == ['vllm_mach.mxfp6.dense']


def test_unavailable_runtime_keeps_plugin_import_light(monkeypatch):
    from vllm_mach import plugin

    monkeypatch.delenv('VLLM_MACH_PROFILE', raising=False)
    monkeypatch.delenv('VLLM_MACH_NATIVE_MXFP8', raising=False)
    monkeypatch.setattr(plugin, 'version', lambda name: '2.14.0+cu130' if name == 'torch' else plugin.BASE_PACKAGES[name])
    monkeypatch.setattr(plugin, 'register_dense_kernel', lambda: False)
    def unexpected():
        pytest.fail('optional runtime opt-out must not import compile/CUDA code')
    monkeypatch.setattr(plugin, 'register_compile_factors', unexpected)
    plugin.register()


def test_incompatible_vllm_skips_external_plugin(monkeypatch, caplog):
    from vllm_mach import plugin

    monkeypatch.delenv("VLLM_MACH_PROFILE", raising=False)
    monkeypatch.delenv("VLLM_MACH_NATIVE_MXFP8", raising=False)
    monkeypatch.setattr(plugin, "version", lambda name: "0.29.1.dev24")
    monkeypatch.setattr(
        plugin,
        "register_dense_kernel",
        lambda: pytest.fail("incompatible vLLM must not register Mach hooks"),
    )

    with caplog.at_level(logging.WARNING, logger=plugin.__name__):
        assert plugin.register() is None

    assert "Skipping vLLM Mach plugin" in caplog.text
    assert "0.29.1.dev24" in caplog.text


@pytest.mark.parametrize('official,version', [(True, None), (False, 3)])
def test_pdl_accepts_qualified_native_abis(monkeypatch, official, version):
    from types import SimpleNamespace as NS
    from vllm_mach.mxfp6 import dense_mxfp8 as adapter
    ops = NS(gemm=NS(default=NS(_schema='gemm(bool use_pdl=False)' if official else 'gemm()')),
             gemm_pdl=object(), gemm_from_float_pdl=object())
    if version is not None:
        ops.pdl_version = lambda: version
    native = NS(quantize_mxfp8_pdl=object())
    monkeypatch.setattr(adapter, 'torch', NS(ops=NS(mxfp8_sm120=ops, mxfp6=native)))
    adapter._require_pdl_runtime.cache_clear()
    try:
        adapter._require_pdl_runtime()
        del native.quantize_mxfp8_pdl
        adapter._require_pdl_runtime.cache_clear()
        with pytest.raises(RuntimeError, match='both rebuilt native libraries'):
            adapter._require_pdl_runtime()
    finally:
        adapter._require_pdl_runtime.cache_clear()

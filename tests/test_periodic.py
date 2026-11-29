"""The periodic transfer function used by SensingDynamics on EMG windows."""

import operator
import subprocess
import sys

import numpy as np
import pytest
import torch
from scipy.signal import butter, freqz

from braindecode_kernels import periodic_zero_phase_filter
from braindecode_kernels import backend, periodic


@pytest.fixture
def coefficients():
    b, a = butter(4, 20.0, btype="low", fs=2000.0)
    return torch.from_numpy(b), torch.from_numpy(a)


def oracle(x, b, a):
    n = x.shape[-1]
    _, response = freqz(b.detach().numpy(), a.detach().numpy(), worN=2 * np.pi * np.arange(n // 2 + 1) / n)
    weights = torch.from_numpy(np.abs(response) ** 2)
    return torch.fft.irfft(torch.fft.rfft(x.double()) * weights, n=n).to(x)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("n", [1, 2, 167, 479, 480, 481, 10_167])
def test_response_and_input_gradient_match_periodic_cpu64(monkeypatch, coefficients, native, n):
    monkeypatch.setattr(backend, "use_native_fft", lambda device: native)
    b, a = coefficients
    gen = torch.Generator().manual_seed(66)
    x = torch.randn(2, 3, n, generator=gen, requires_grad=True)
    incoming = torch.randn(x.shape, generator=gen)
    ref = oracle(x, b, a)
    got = periodic_zero_phase_filter(x, b, a)
    (ref_grad,) = torch.autograd.grad(ref, x, incoming)
    (grad,) = torch.autograd.grad(got, x, incoming)
    torch.testing.assert_close(got, ref, rtol=1.3e-5, atol=1.2e-6)
    torch.testing.assert_close(grad, ref_grad, rtol=1.3e-5, atol=1.2e-6)


@pytest.mark.parametrize("native", [False, True])
def test_dc_nyquist_and_wrap(monkeypatch, coefficients, native):
    monkeypatch.setattr(backend, "use_native_fft", lambda device: native)
    b, a = coefficients
    n = 480
    dc = torch.ones(n, dtype=torch.float64)
    nyquist = dc.clone()
    nyquist[1::2] = -1
    impulse = torch.zeros_like(dc)
    impulse[-1] = 1
    probes = torch.stack((dc, nyquist, impulse))
    out = periodic_zero_phase_filter(probes, b, a)
    torch.testing.assert_close(out, oracle(probes, b, a), atol=2e-10, rtol=2e-10)
    torch.testing.assert_close(out[0], dc, atol=2e-10, rtol=0)
    assert out[-1, 0] > 0.02


@pytest.mark.parametrize("native", [False, True])
def test_source_reload_alias_and_dtype_changes(monkeypatch, coefficients, native):
    monkeypatch.setattr(backend, "use_native_fft", lambda device: native)
    source = torch.nn.Module()
    b, a = coefficients
    source.register_buffer("b", b.clone())
    source.register_buffer("a", a.clone())
    x = torch.randn(2, 480)

    def filtered(inp):
        return periodic_zero_phase_filter(inp, source.b, source.a)

    with torch.inference_mode():
        first = filtered(x)
    saved = source.state_dict()
    source.load_state_dict({"b": b * 0.7, "a": a}, strict=True)
    second = filtered(x.requires_grad_())
    torch.testing.assert_close(second, 0.49 * first, atol=2e-7, rtol=1e-5)
    torch.autograd.grad(second.square().mean(), x)
    # The state_dict aliases the source buffers. NumPy writes bypass the
    # PyTorch version counter, but must invalidate any previously used response.
    saved["b"].numpy()[0] *= 0.85
    third = filtered(x)
    torch.testing.assert_close(third, oracle(x, source.b, source.a), atol=2e-7, rtol=1e-5)
    assert not torch.allclose(third, second)
    for dtype in (torch.float16, torch.bfloat16, torch.float64):
        sample = x.detach().to(dtype)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            y = filtered(sample)
        assert y.dtype == dtype
        torch.testing.assert_close(
            y,
            oracle(sample, source.b, source.a),
            atol=2e-3 if dtype != torch.float64 else 2e-10,
            rtol=0.006 if dtype != torch.float64 else 2e-9,
        )


@pytest.mark.parametrize("native", [False, True])
def test_trainable_coefficients_across_backward_calls(monkeypatch, native):
    monkeypatch.setattr(backend, "use_native_fft", lambda device: native)
    dtype = torch.float64
    b = torch.tensor([0.5, 0.2, 0.1], dtype=dtype, requires_grad=True)
    a = torch.tensor([1.0, -0.25, 0.15], dtype=dtype, requires_grad=True)
    x = torch.randn(2, 17, dtype=dtype, requires_grad=True)
    for _ in range(2):
        assert torch.autograd.gradcheck(
            periodic_zero_phase_filter, (x, b, a), atol=3e-7, rtol=3e-5, fast_mode=True
        )


def test_real_fallback_has_linear_cached_storage(monkeypatch, coefficients):
    monkeypatch.setattr(backend, "use_native_fft", lambda device: False)
    b, a = coefficients
    n = 10_167
    weights = periodic._prepare(b, a, n, torch.device("cpu"), torch.float32)
    assert sum(t.numel() for t in weights) < 64 * n


@pytest.mark.parametrize("bad", ["empty", "rank", "complex", "int"])
def test_invalid_filter_coefficients(coefficients, bad):
    b, a = coefficients
    bad_b = {"empty": b[:0], "rank": b[None], "complex": b.to(torch.complex128), "int": b.long()}[bad]
    with pytest.raises(ValueError, match="one-dimensional real floating-point CPU tensors"):
        periodic_zero_phase_filter(torch.ones(32), bad_b, a)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
def test_mps_coefficient_gradients_return_to_cpu_before_float64_cast():
    x = torch.randn(2, 39, dtype=torch.float32)
    b = torch.tensor([0.5, 0.2], dtype=torch.float64, requires_grad=True)
    a = torch.tensor([1.0, -0.25], dtype=torch.float64, requires_grad=True)
    q = torch.randn_like(x)
    cpu = periodic_zero_phase_filter(x, b, a)
    dev = periodic_zero_phase_filter(x.to("mps"), b, a)
    ref = torch.autograd.grad(cpu, (b, a), q)
    got = torch.autograd.grad(dev, (b, a), q.to("mps"))
    for left, right in zip(got, ref):
        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)


def test_dynamo_runs_with_current_coefficients_and_new_lengths(monkeypatch, coefficients):
    monkeypatch.setattr(backend, "use_native_fft", lambda device: False)
    b, a = coefficients
    executions = []
    aot_backend = torch._dynamo.lookup_backend("aot_eager")

    def counting_backend(graph, inputs):
        run = aot_backend(graph, inputs)

        def execute(*args):
            out = run(*args)
            executions.append(1)
            return out

        return execute

    torch.compiler.reset()
    try:
        run = torch.compile(
            lambda x: periodic_zero_phase_filter(x, b, a), backend=counting_backend, dynamic=False
        )
        for n in [479, 480, 479]:
            with torch.no_grad():
                b.mul_(0.93)
            x = torch.randn(2, n, requires_grad=True)
            q = torch.randn_like(x)
            before = len(executions)
            got = run(x)
            ref = oracle(x, b, a)
            assert len(executions) > before
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
            (grad,) = torch.autograd.grad(got, x, q)
            (expected,) = torch.autograd.grad(ref, x, q)
            torch.testing.assert_close(grad, expected, rtol=1e-5, atol=1e-6)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_autocast_keeps_compiled_filter_backward_in_working_precision(monkeypatch, coefficients, dtype):
    monkeypatch.setattr(backend, "use_native_fft", lambda device: False)
    b, a = coefficients
    gen = torch.Generator().manual_seed(14)
    x = torch.randn(2, 3, 479, generator=gen).to(dtype).requires_grad_()
    q = torch.randn(x.shape, generator=gen).to(dtype)
    ref = periodic_zero_phase_filter(x, b, a)
    (expected,) = torch.autograd.grad(ref, x, q)
    traced_matmuls = []
    aot_backend = torch._dynamo.lookup_backend("aot_eager")

    def compile_graph(graph, inputs):
        traced_matmuls.extend(node for node in graph.graph.nodes if node.target is operator.matmul)
        return aot_backend(graph, inputs)

    torch.compiler.reset()
    try:
        run = torch.compile(lambda value: periodic_zero_phase_filter(value, b, a), backend=compile_graph)
        with torch.autocast("cpu", dtype=dtype):
            got = run(x)
        (grad,) = torch.autograd.grad(got, x, q)
        assert traced_matmuls and got.dtype == grad.dtype == dtype
        assert (grad.float() - expected.float()).norm() <= 5e-5 * expected.float().norm()
    finally:
        torch.compiler.reset()


def test_sensingdynamics_checkpoint_and_public_input_match_full_model_gradients():
    module = pytest.importorskip("braindecode.models.sensingdynamics")
    torch.manual_seed(287)
    model = module.SensingDynamics(
        n_chans=16,
        n_outputs=3,
        n_times=481,
        sfreq=2000.0,
        temporal_channels=16,
        mid_channels=8,
        spatial_channels=8,
        mlp_hidden=24,
    ).eval()
    checkpoint = {name: value.clone() for name, value in model.state_dict().items()}
    x = torch.randn(2, 16, 481, requires_grad=True)
    projection = torch.randn(2, 481, 3)
    leaves = (x, *model.parameters())
    for gain in (1.0, 0.85):
        updated = {**checkpoint, "lowpass.b_coeffs": checkpoint["lowpass.b_coeffs"] * gain}
        model.load_state_dict(updated, strict=True)
        state = model.state_dict()
        b, a = state["lowpass.b_coeffs"], state["lowpass.a_coeffs"]
        expected = model(x)
        actual = model(x, x_lowpass=periodic_zero_phase_filter(x, b, a))
        expected_grads = torch.autograd.grad(expected, leaves, projection)
        actual_grads = torch.autograd.grad(actual, leaves, projection)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-7)
        for got, ref in zip(actual_grads, expected_grads):
            torch.testing.assert_close(got, ref, rtol=3e-5, atol=5e-6)


def test_package_import_leaves_dynamo_unloaded_until_periodic_filter_use():
    code = """import sys
import torch
before = "torch._dynamo" in sys.modules
import braindecode_kernels
assert ("torch._dynamo" in sys.modules) == before
assert "periodic_zero_phase_filter" in dir(braindecode_kernels)
from braindecode_kernels import periodic_zero_phase_filter
assert periodic_zero_phase_filter is braindecode_kernels.periodic_zero_phase_filter
"""
    subprocess.run([sys.executable, "-c", code], check=True)

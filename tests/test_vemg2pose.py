"""Public VEMG2Pose behavior with CPU standing in for an eager Gaudi compiler."""

import copy
import io

import pytest
import torch
from torch import nn

from braindecode_kernels import compile_vemg2pose


def model(parameterization="hybrid", **kwargs):
    module = pytest.importorskip("braindecode.models.vemg2pose")
    pytest.importorskip("hpu_ops.recurrent")
    torch.manual_seed(41)
    return module.VEMG2Pose(
        n_outputs=3,
        n_chans=4,
        sfreq=250.0,
        n_times=640,
        encoder_channels=16,
        feature_dim=5,
        hidden_size=10,
        tds_channels=4,
        tds_blocks=1,
        stem_kernel_sizes=(3, 3),
        tds_subsample_kernels=(3, 3),
        tds_kernel_widths=(3, 3),
        num_position_steps=10,
        parameterization=parameterization,
        **kwargs,
    ).eval()


def fixture(net):
    return torch.randn(2, 4, net.left_context + 45), torch.randn(2, 3)


def install(net):
    from braindecode_kernels.vemg2pose import _install

    return _install(net, "cpu", "eager")


@pytest.mark.parametrize("mode", ["hybrid", "velocity", "position"])
@pytest.mark.parametrize("use_anchor", [True, False])
def test_feedback_preserves_outputs_and_gradients(mode, use_anchor):
    original = model(mode)
    x, anchor = fixture(original)
    candidate = copy.deepcopy(original)
    parameters = tuple(candidate.parameters())
    assert install(candidate) is candidate and candidate._compiled_call_impl is not None
    assert all(a is b for a, b in zip(parameters, candidate.parameters()))
    assert install(candidate) is candidate

    def evaluate(net):
        signal = x.clone().requires_grad_()
        initial = anchor.clone().requires_grad_() if use_anchor else None
        output = net(signal, initial)
        inputs = [signal, *([initial] if use_anchor else []), *net.parameters()]
        grad = torch.autograd.grad(output.square().sum(), inputs)
        return output, *grad

    for actual, expected in zip(evaluate(candidate), evaluate(original)):
        torch.testing.assert_close(actual, expected, rtol=3.0e-5, atol=3.0e-6)
    assert candidate.state_dict().keys() == original.state_dict().keys()
    torch.testing.assert_close(
        candidate.tracking_forward(x, anchor), original(x, anchor)
    )


def test_hooks_and_replaced_modules_keep_their_original_calls(monkeypatch):
    from braindecode_kernels import vemg2pose

    original = model()
    other = install(copy.deepcopy(original))
    x, anchor = fixture(original)

    def unexpected(*args):
        raise AssertionError(
            "a hooked or replaced module reached the optimized feedback loop"
        )

    monkeypatch.setattr(vemg2pose, "_rollout", unexpected)
    calls = []

    def hook(module, args, output):
        calls.append(tuple(t.shape for t in args))
        return output * 0.5

    with original.final_layer.register_forward_hook(hook):
        ref = original(x, anchor)
        count = len(calls)
    with other.final_layer.register_forward_hook(hook):
        got = other(x, anchor)
    assert count == 9 and len(calls) == 2 * count
    torch.testing.assert_close(got, ref)
    seen = []

    def pre(module, args, kwargs):
        seen.append((args, tuple(kwargs)))

    with other.register_forward_pre_hook(pre, with_kwargs=True):
        other(x=x, y0=anchor)
    assert seen == [((), ("x", "y0"))]

    original.decoder.activation = nn.Tanh()
    other.decoder.activation = nn.Tanh()
    torch.testing.assert_close(other(x, anchor), original(x, anchor))


def test_native_paths_and_serialization(monkeypatch):
    from braindecode_kernels import vemg2pose

    original = model()
    candidate = install(copy.deepcopy(original))
    x, anchor = fixture(original)
    with torch.no_grad():
        expected = original(x, anchor)
        torch.testing.assert_close(copy.deepcopy(candidate)(x, anchor), expected)
        f = io.BytesIO()
        torch.save(candidate, f)
        f.seek(0)
        torch.testing.assert_close(
            torch.load(f, weights_only=False)(x, anchor), expected
        )
        scripted = torch.jit.script(candidate)
        torch.testing.assert_close(scripted(x, anchor), expected)

    def unexpected(*args):
        raise AssertionError("a native-only mode entered the compiled feedback loop")

    monkeypatch.setattr(vemg2pose, "_rollout", unexpected)
    with torch.inference_mode():
        torch.testing.assert_close(candidate(x, anchor), original(x, anchor))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(candidate(x, anchor), original(x, anchor))
    short = x[:, :, : original.left_context]
    with pytest.raises(ValueError) as native:
        original(short)
    with pytest.raises(ValueError) as adapted:
        candidate(short)
    assert str(adapted.value) == str(native.value)


def test_other_decoders_and_public_cpu_call_are_unchanged():
    mlp = model(decoder="mlp", decoder_hidden_sizes=(10,))
    assert install(mlp) is mlp and mlp._compiled_call_impl is None
    if not hasattr(torch, "hpu") or not torch.hpu.is_available():
        lstm = model()
        assert compile_vemg2pose(lstm) is lstm and lstm._compiled_call_impl is None


def test_existing_recurrent_helper_and_custom_compiled_child(monkeypatch):
    from hpu_ops import recurrent
    from braindecode_kernels import vemg2pose

    original = model()
    x, anchor = fixture(original)
    compiled = copy.deepcopy(original)
    recurrent.compile_modules(compiled, "cpu", "eager")
    install(compiled)
    calls = []
    rollout = vemg2pose._rollout

    def observe(*args):
        calls.append(1)
        return rollout(*args)

    monkeypatch.setattr(vemg2pose, "_rollout", observe)
    torch.testing.assert_close(compiled(x, anchor), original(x, anchor))
    assert calls == [1]
    compiled.final_layer.compile(backend="eager")
    torch.testing.assert_close(compiled(x, anchor), original(x, anchor))
    assert calls == [1]


def test_strict_export_uses_the_original_module():
    original = model()
    candidate = install(copy.deepcopy(original))
    x, anchor = fixture(original)
    # One rollout step also exports with the native PyTorch 2.6 LSTM tracer.
    inputs = (x[..., : original.left_context + 1], anchor)
    native = torch.export.export(original, inputs, strict=True)
    adapted = torch.export.export(candidate, inputs, strict=True)
    torch.testing.assert_close(adapted.module()(*inputs), native.module()(*inputs))


@pytest.mark.parametrize("mode", ["hybrid", "position", "velocity"])
def test_varying_rollouts_keep_compiled_blocks_across_gradient_contexts(mode):
    from braindecode_kernels.vemg2pose import _install

    class CountBlocks:
        calls = 0

        def __call__(self, graph, inputs):
            def execute(*args):
                self.calls += 1
                return graph.forward(*args)

            return execute

    # Other tests use a different backend. Give this instrumented process a fresh Dynamo cache.
    torch.compiler.reset()
    net = model(mode)
    counter = CountBlocks()
    _install(net, "cpu", counter)
    # A hybrid window with two position steps has velocity tails of all four lengths.
    for rollout in (3, 4, 5, 6, 10, 17):
        for batch in (2, 3):
            x = torch.randn(batch, net.n_chans, net.left_context + 5 * rollout)
            anchor = torch.randn(batch, net.n_outputs)
            for recording in (False, True):
                with torch.set_grad_enabled(recording):
                    start = counter.calls
                    net(x, anchor)
                    position_steps = 2 if mode == "hybrid" else 0
                    expected = (position_steps + 3) // 4 + (
                        rollout - position_steps + 3
                    ) // 4
                    assert counter.calls - start == expected


def test_unrelated_model_does_not_require_gaudi_extensions(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch, "hpu", SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setitem(sys.modules, "hpu_ops", None)
    net = nn.Linear(3, 2)
    assert compile_vemg2pose(net) is net
    assert net._compiled_call_impl is None


def test_feedback_uses_the_installed_model_resampling_grid():
    original = model("velocity")
    # Increase the decoder's signal dependence to expose historical feature grids.
    with torch.no_grad():
        for parameter in original.decoder.parameters():
            parameter.mul_(9)
        original.final_layer.weight.mul_(9)
    other = install(copy.deepcopy(original))
    assert other._compiled_call_impl is not None
    x = torch.randn(2, original.n_chans, original.left_context + 315)
    with torch.no_grad():
        torch.testing.assert_close(other(x), original(x), rtol=3e-5, atol=2e-6)


def test_optional_model_arguments_use_native_call_semantics():
    import inspect

    original = model()
    other = install(copy.deepcopy(original))
    x, anchor = fixture(original)
    if "return_features" not in inspect.signature(original.forward).parameters:
        with pytest.raises(TypeError):
            other(x, return_features=True)
        return
    for args, kwargs in (
        ((x,), {"return_features": True}),
        ((x, anchor, True), {}),
        ((x, anchor), {"return_features": False}),
    ):
        torch.testing.assert_close(other(*args, **kwargs), original(*args, **kwargs))

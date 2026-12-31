"""Rewritten spatial convolutions against Braindecode's own forward."""

import copy
import io

import pytest
import torch
from torch import nn

models = pytest.importorskip("braindecode.models")

from braindecode_kernels import fast_spatial_convs, spatial  # noqa: E402


@pytest.fixture
def always(monkeypatch):
    monkeypatch.setattr(spatial, "_is_faster", lambda *_: True)


def build(name, n_chans=8, n_times=400, **kwargs):
    torch.manual_seed(0)
    model = getattr(models, name)(
        n_chans=n_chans, n_outputs=2, n_times=n_times, drop_prob=0.0, **kwargs
    ).double()
    return model, torch.randn(4, n_chans, n_times, dtype=torch.float64)


CASES = [
    ("ShallowFBCSPNet", {}),
    ("ShallowFBCSPNet", {"n_chans": 1}),
    ("Deep4Net", {"n_times": 700}),
    ("EEGNet", {"kernel_length": 64}),
    ("EEGNet", {"kernel_length": 33, "D": 3, "F2": 24}),
]


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("name, kwargs", CASES)
def test_only_rounding_changes(always, monkeypatch, name, kwargs, training):
    original, x = build(name, **kwargs)
    model = fast_spatial_convs(copy.deepcopy(original), x)
    results = []
    for net in (original, model):
        net.train(training)
        signal = x.clone().requires_grad_()
        out = net(signal)
        out.square().sum().backward()
        grads = {k: p.grad for k, p in net.named_parameters()}
        results.append((out, signal.grad, grads, dict(net.state_dict())))
    torch.testing.assert_close(results[1], results[0], rtol=1e-9, atol=1e-9)
    # and the rewrite did run
    fast = next(m for m in model.modules() if "forward" in vars(m))
    calls = []
    installed = fast.forward.args
    fast.forward = type(fast.forward)(
        spatial._forward,
        installed[0],
        lambda module, x: calls.append(1) or installed[1](module, x),
        *installed[2:],
    )
    model(x)
    assert calls == [1]


@pytest.mark.parametrize("stride, bias", [(1, True), (2, False)])
def test_combined_conv_options(stride, bias):
    from braindecode.modules import CombinedConv

    conv = CombinedConv(5, 3, 4, 7, bias_time=bias, bias_spat=bias, stride=(stride, 1))
    conv.conv_time.dilation = (2, 1)
    conv = conv.double()
    x = torch.randn(2, 1, 60, 5, dtype=torch.float64)
    assert spatial._combined_supported(conv, x)
    torch.testing.assert_close(spatial._combined(conv, x), conv(x))
    assert not spatial._combined_supported(conv, torch.randn(2, 1, 60, 6))


def test_keeps_only_what_is_faster(monkeypatch):
    model, x = build("ShallowFBCSPNet")
    winners = {True}  # training steps only
    monkeypatch.setattr(spatial, "_is_faster", lambda m, f, x, grad, s: grad in winners)
    calls = []
    fast, supported = spatial._rewrites()[spatial_type(model)]
    monkeypatch.setattr(
        spatial, "_combined", lambda module, x: calls.append(x.shape[0]) or fast(module, x)
    )
    fast_spatial_convs(model, x)
    with torch.no_grad():
        model(x)
    assert calls == []
    model(x)
    assert calls == [4]
    model(x[:2])  # not measured
    assert calls == [4]
    fast_spatial_convs(model, x[:2])
    model(x[:2])
    model(x)
    assert calls == [4, 2, 4]
    winners.clear()  # measured again, and no longer faster
    fast_spatial_convs(model, x)
    fast_spatial_convs(model, x[:2])
    assert not any("forward" in vars(m) for m in model.modules())


def spatial_type(model):
    return next(type(m) for m in model.modules() if type(m) in spatial._rewrites())


def test_measuring_leaves_the_model_as_it_was():
    model, x = build("EEGNet")
    model.train()
    model.conv_spatial.eval()
    before = copy.deepcopy(model.state_dict())
    modes = [m.training for m in model.modules()]
    rng = torch.get_rng_state()
    assert fast_spatial_convs(model, x) is model
    torch.testing.assert_close(dict(model.state_dict()), dict(before), rtol=0, atol=0)
    assert [m.training for m in model.modules()] == modes
    assert all(p.grad is None for p in model.parameters())
    assert torch.equal(torch.get_rng_state(), rng)


def test_eegnet_runs_hooked_or_replaced_layers(always):
    model, x = build("EEGNet")
    fast_spatial_convs(model, x)
    seen = []
    hook = model.bnorm_temporal.register_forward_hook(lambda *_: seen.append(1))
    model(x)
    assert seen == [1]
    hook.remove()
    model.conv_temporal = nn.Sequential(model.conv_temporal)
    model(x)  # e.g. a LoRA wrapper: Braindecode's own forward


@pytest.mark.parametrize("name", ["EEGNet", "ShallowFBCSPNet"])
def test_copies_use_their_own_weights(always, name):
    model, x = build(name)
    expected = fast_spatial_convs(model, x).eval()(x)
    clones = [copy.deepcopy(model)]
    if name != "EEGNet":  # torch does not pickle its parametrized weights
        buffer = io.BytesIO()
        torch.save(model, buffer)
        buffer.seek(0)
        clones.append(torch.load(buffer, weights_only=False))
    for clone in clones:
        torch.testing.assert_close(clone(x), expected)
        with torch.no_grad():
            for parameter in clone.parameters():
                parameter.zero_()
        assert not torch.allclose(clone(x), expected)
        torch.testing.assert_close(model(x), expected)


def test_other_models_are_unchanged():
    model = nn.Sequential(nn.Linear(4, 2))
    assert fast_spatial_convs(model, torch.randn(3, 4)) is model
    assert "forward" not in vars(model[0])

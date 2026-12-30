"""Opt-in faster spatial convolutions, kept only where they are measured to be faster.

The two rewrites come from pull requests to Braindecode: molinzhao27's single 1-D
convolution for ``CombinedConv`` (braindecode#2120), and manobhisriram's use in EEGNet
of the spatial-first form that MSVTNet has (braindecode#2017).
"""

from __future__ import annotations

import copy
import functools
import logging
import time
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)

# A rewrite must beat the original by this factor: timings are noisy.
_MIN_SPEEDUP = 1.1


def _combined_supported(conv, x):
    return (
        x.ndim == 4
        and x.shape[1] == 1
        and x.shape[3] == conv.conv_spat.weight.shape[3]
        and conv.conv_time.dilation[1] == 1
    )


def _combined(conv, x):
    """``CombinedConv.forward`` as a 1-D convolution with the channels as features."""
    time_weight = conv.conv_time.weight.flatten(1)  # (filters_time, kernel)
    spat_weight = conv.conv_spat.weight.squeeze(2)  # (filters_spat, filters_time, chans)
    bias = conv.conv_spat.bias
    if conv.conv_time.bias is not None:
        time_bias = spat_weight.sum(-1) @ conv.conv_time.bias
        bias = time_bias if bias is None else time_bias + bias
    out = F.conv1d(
        x.squeeze(1).transpose(1, 2),  # (batch, chans, times)
        spat_weight.transpose(1, 2) @ time_weight,  # (filters_spat, chans, kernel)
        bias,
        stride=conv.conv_spat.stride[0],
        dilation=conv.conv_time.dilation[0],
    )
    return out.unsqueeze(-1)


def _eegnet_supported(model, x):
    from braindecode.modules import Conv2dWithConstraint

    temporal, norm = model.conv_temporal, model.bnorm_temporal
    skipped = (temporal, norm, model.conv_spatial)
    return (
        type(temporal) is nn.Conv2d
        and type(norm) is nn.BatchNorm2d
        and norm.affine
        and isinstance(model.conv_spatial, Conv2dWithConstraint)
        and not torch.is_autocast_enabled(x.device.type)
        # their hooks would not run
        and not any(
            m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
            for m in skipped
        )
    )


def _eegnet(model, x):
    """``EEGNet.forward`` with the spatial weights applied before the temporal ones."""
    from braindecode.models.msvtnet import _TSConv

    # A leading zero turns an even kernel's k // 2 padding into the "same" of an odd one.
    weight = model.conv_temporal.weight
    even = 1 - weight.shape[-1] % 2
    temporal = SimpleNamespace(weight=F.pad(weight, (even, 0)))
    x = F.pad(model.dimshuffle(model.ensuredims(x)), (even, 0))
    layers = (temporal, model.bnorm_temporal, model.conv_spatial)
    x = _TSConv._spatial_first(layers, x)
    names = list(model._modules)
    for name in names[names.index("conv_spatial") + 1 :]:
        x = model._modules[name](x)
    return x


def _rewrites():
    from braindecode.models import EEGNet
    from braindecode.modules import CombinedConv

    return {
        CombinedConv: (_combined, _combined_supported),
        EEGNet: (_eegnet, _eegnet_supported),
    }


def _forward(module, fast, supported, measured, *args, **kwargs):
    if len(args) == 1 and not kwargs:
        x = args[0]
        key = (torch.is_grad_enabled(), x.shape, x.dtype, x.device.type)
        if key in measured and supported(module, x):
            return fast(module, x)
    return type(module).forward(module, *args, **kwargs)


def _time(forward, module, x, grad, synchronize):
    synchronize()
    start = time.perf_counter()
    with torch.set_grad_enabled(grad):
        out = forward(module, x)
        if grad:
            out.sum().backward()
    synchronize()
    return time.perf_counter() - start


def _is_faster(module, fast, x, grad, synchronize, repeats=5):
    """Whether *fast* beats the module's forward, on a copy: training steps update it."""
    module = copy.deepcopy(module).train(grad)
    best = {}
    for repeat in range(repeats):  # interleaved, so that a busy machine slows both
        for forward in (type(module).forward, fast):
            seconds = _time(forward, module, x, grad, synchronize)
            if repeat >= 2:  # warm-up
                best[forward] = min(seconds, best.get(forward, seconds))
    original, new = best[type(module).forward], best[fast]
    logger.info(
        "%s, %s of %s: %.2f ms, rewritten %.2f ms",
        type(module).__name__,
        "training step" if grad else "inference",
        tuple(x.shape),
        original * 1e3,
        new * 1e3,
    )
    return new * _MIN_SPEEDUP < original


def fast_spatial_convs(model, x):
    """Speed up the spatial convolutions of a Braindecode model, where it helps.

    Rewrites the merged convolution of ShallowFBCSPNet and Deep4Net, and the first
    layers of EEGNet. Whether that is faster depends on the device, the number of
    channels, the kernel length and the batch size, so each rewrite is timed on ``x``,
    for training steps and for inference, and only used where it wins. Batches of
    another shape, dtype or device type run as before: call again with one of them to
    measure it too.

    Outputs, gradients and batch-norm statistics change by rounding only. Parameters
    and state-dict keys do not change. ``x`` is a batch as the model gets it, on the
    model's device; the model is updated in place and returned. Call it after moving,
    wrapping (e.g. LoRA) or converting the model, and before compiling it. A model
    pickled whole needs this package to load; its state dict does not.
    """
    device = x.device.type
    if device == "cpu":
        synchronize = lambda: None  # noqa: E731
    else:
        synchronize = getattr(getattr(torch, device, None), "synchronize", None)
        if synchronize is None:  # e.g. XLA, which runs lazily: nothing to time
            logger.warning("Cannot time %s: the model is unchanged", device)
            return model

    rewrites = _rewrites()
    modules = {m: rewrites[type(m)] for m in model.modules() if type(m) in rewrites}
    inputs = {}
    hooks = [
        m.register_forward_pre_hook(
            lambda module, args: inputs.setdefault(module, args[0].detach().clone())
        )
        for m in modules
    ]
    modes = [(m, m.training) for m in model.modules()]
    try:
        with torch.no_grad():
            model.eval()(x)
    finally:
        for hook in hooks:
            hook.remove()
        for module, training in modes:
            module.training = training

    for module, seen in inputs.items():
        fast, supported = modules[module]
        if not supported(module, seen):
            continue
        measured = {
            (grad, seen.shape, seen.dtype, device)
            for grad in (True, False)
            if _is_faster(module, fast, seen, grad, synchronize)
        }
        installed = vars(module).get("forward")
        if isinstance(installed, functools.partial) and installed.func is _forward:
            # other shapes keep what they were measured to need
            here = (seen.shape, seen.dtype, device)
            measured |= {key for key in installed.args[3] if key[1:] != here}
        elif installed is not None:  # patched by someone else
            continue
        if measured:
            module.forward = functools.partial(
                _forward, module, fast, supported, measured
            )
        else:
            vars(module).pop("forward", None)
    return model

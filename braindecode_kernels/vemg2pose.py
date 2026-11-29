"""Opt-in compiled feedback blocks for the dense Gaudi VEMG2Pose decoder."""

from __future__ import annotations

import ast
import functools
import inspect
import textwrap

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks


def _pose_block(
    phase, slope, scale, features, pose, hidden, cell, head_weight, head_bias, *weights
):
    from hpu_ops.recurrent import _lstm_step

    outputs = []
    for feature in features.unbind(0):
        decoder_input = torch.cat((feature, pose), dim=-1)
        activation, hidden, cell = _lstm_step(decoder_input, hidden, cell, *weights)
        pred = F.linear(F.leaky_relu(activation, slope), head_weight, head_bias) * scale
        if phase == "hybrid_position":
            pose = pred.chunk(2, dim=-1)[0]
        elif phase == "hybrid_velocity":
            pose = pose + pred.chunk(2, dim=-1)[1]
        elif phase == "velocity":
            pose = pose + pred
        else:
            pose = pred
        outputs.append(pose)
    return torch.stack(outputs), pose, hidden, cell


@functools.lru_cache(maxsize=32)
def _feedback(phase, slope, scale, recording):
    # Each frame has its own Dynamo budget for changing batch and tail lengths.
    if phase in ("hybrid_position", "position"):
        if recording:

            def position(*inputs):
                return _pose_block(phase, slope, scale, *inputs)

            return position

        def frozen_position(*inputs):
            return _pose_block(phase, slope, scale, *inputs)

        return frozen_position

    if recording:

        def velocity(*inputs):
            return _pose_block(phase, slope, scale, *inputs)

        return velocity

    def frozen_velocity(*inputs):
        return _pose_block(phase, slope, scale, *inputs)

    return frozen_velocity


@torch._dynamo.disable(recursive=False)
def _rollout(model, features, pose, hidden, cell, position_steps, backend):
    from hpu_ops.recurrent import _step

    core = model.decoder.lstm
    head = model.final_layer
    weights = (head.weight, head.bias, *core._flat_weights)
    recording = torch.is_grad_enabled() and any(
        t.requires_grad for t in (features, pose, *weights)
    )
    if recording:
        # Fresh states and carried states use the same recipe. A detached anchor
        # keeps its caller's gradient contract when state gradients are internal.
        hidden.requires_grad_(True)
        cell.requires_grad_(True)
        if not pose.requires_grad:
            pose = pose.detach().requires_grad_(True)
    else:
        features, pose = features.detach(), pose.detach()
        weights = tuple(w.detach() for w in weights)
    series = features.permute(2, 0, 1)
    if model.parameterization == "hybrid":
        cut = min(series.size(0), max(0, position_steps))
        phases = ((series[:cut], "hybrid_position"), (series[cut:], "hybrid_velocity"))
    else:
        phases = ((series, model.parameterization),)

    parts = []
    for values, phase in phases:
        if values.size(0):
            block = _feedback(
                phase,
                model.decoder.activation.negative_slope,
                model.output_scalar,
                recording,
            )
            for steps in values.split(4):
                steps = steps.clone(memory_format=torch.contiguous_format)
                # Hybrid position feedback is a slice of a double-width projection.
                with torch.set_grad_enabled(recording):
                    output, pose, hidden, cell = _step(
                        block, backend, steps, pose.contiguous(), hidden, cell, *weights
                    )
                parts.append(output)
    return torch.cat(parts).permute(1, 2, 0)


def _forward(model, device_type, backend, feature_alignment, x, y0=None):
    if (
        type(x) is not torch.Tensor
        or x.device.type != device_type
        or x.dtype != torch.float32
        or x.layout != torch.strided
        or x.is_nested
        or x.ndim != 3
        or x.size(0) == 0
        or x.size(1) != model.n_chans
        or x.size(2) <= model.left_context
        or torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled(device_type)
        or torch._C._are_functorch_transforms_active()
        or torch._C._len_torch_dispatch_stack() != 0
        or torch.autograd.forward_ad._current_level >= 0
    ):
        return model.forward(x, y0)
    if y0 is not None and (
        type(y0) is not torch.Tensor
        or y0.device != x.device
        or y0.dtype != x.dtype
        or y0.layout != torch.strided
        or y0.is_nested
        or y0.shape != (x.size(0), model.n_outputs)
    ):
        return model.forward(x, y0)
    core, head = model.decoder.lstm, model.final_layer
    core._update_flat_weights()
    weights = (*core._flat_weights, head.weight, head.bias)
    width = core.hidden_size
    gates = 4 * width
    shapes = (
        (gates, core.input_size),
        (gates, width),
        (gates,),
        (gates,),
        (gates, width),
        (gates, width),
        (gates,),
        (gates,),
        (head.out_features, width),
        (head.out_features,),
    )
    if len(weights) != len(shapes) or any(
        type(w) not in (nn.Parameter, torch.Tensor)
        or w.device != x.device
        or w.dtype != x.dtype
        or w.layout != torch.strided
        or w.shape != shape
        for w, shape in zip(weights, shapes)
    ):
        return model.forward(x, y0)

    batch, _, times = x.shape
    features = model.encoder(x)
    valid = times - model.left_context
    steps = max(1, int(round(valid / model.input_sfreq * model.rollout_rate)))
    features = F.interpolate(
        features, size=steps, mode="linear", align_corners=feature_alignment
    )
    position_steps = int(
        round(model.num_position_steps * (model.rollout_rate / model.input_sfreq))
    )
    pose = x.new_zeros((batch, model.n_outputs)) if y0 is None else y0
    hidden = x.new_zeros((model._state_layers, batch, model._state_size))
    trajectory = _rollout(
        model, features, pose, hidden, torch.zeros_like(hidden), position_steps, backend
    )
    trajectory = F.interpolate(
        trajectory, size=valid, mode="linear", align_corners=False
    )
    return model.trajectory_to_sequence(trajectory)


def _supported(model):
    from braindecode.models import vemg2pose
    from einops.layers.torch import Rearrange

    decoder, head = model.decoder, model.final_layer
    if (
        type(decoder) is not getattr(vemg2pose, "_LstmPoseDecoder", None)
        or not hasattr(vemg2pose, "_Conv1dBlock")
        or type(head) is not nn.Linear
    ):
        return False
    core = decoder.lstm
    return (
        type(core) is nn.LSTM
        and core.num_layers == 2
        and core.bias
        and core.batch_first
        and not core.bidirectional
        and core.dropout == 0
        and core.proj_size == 0
        and type(decoder.activation) is nn.LeakyReLU
        and not decoder.activation.inplace
        and type(decoder.add_time_axis) is Rearrange
        and decoder.add_time_axis.pattern == "batch features -> batch 1 features"
        and type(decoder.remove_time_axis) is Rearrange
        and decoder.remove_time_axis.pattern == "batch 1 features -> batch features"
        and model._state_layers == 2
        and model._state_size == core.hidden_size
        and type(model.output_scalar) in (int, float)
        and model.parameterization in ("hybrid", "position", "velocity")
        and head.bias is not None
        and head.in_features == core.hidden_size
        and head.out_features
        == model.n_outputs * (2 if model.parameterization == "hybrid" else 1)
    )


def _writable_conv_output(
    module, inputs: tuple[torch.Tensor], output: torch.Tensor
) -> torch.Tensor:
    # Gaudi2 can physically permute a Conv1d result while reporting contiguous
    # public strides. A following native in-place ReLU would address it in the wrong order.
    if output.device.type == "hpu":
        return output.clone(memory_format=torch.contiguous_format)
    return output


def _protect_encoder_outputs(model):
    from braindecode.models.vemg2pose import _Conv1dBlock

    for block in model.encoder.modules():
        if (
            type(block) is not _Conv1dBlock
            or type(block.conv) is not nn.Sequential
            or len(block.conv) < 2
        ):
            continue
        conv, relu = block.conv[0], block.conv[1]
        if (
            type(conv) is nn.Conv1d
            and type(relu) is nn.ReLU
            and relu.inplace
            and _writable_conv_output not in conv._forward_hooks.values()
        ):
            conv.register_forward_hook(_writable_conv_output, prepend=True)


def _hooked(module):
    return (
        module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or any(
            hook is not _writable_conv_output for hook in module._forward_hooks.values()
        )
    )


def _call(model, device_type, backend, feature_alignment, *args, **kwargs):
    # PyTorch invokes the compiled-call slot before Module's hooks. Preserve the original
    # argument list and call machinery whenever a user instruments or replaces a bypassed layer.
    if hasattr(torch.compiler, "is_exporting"):
        if torch.compiler.is_exporting():
            return model._call_impl(*args, **kwargs)
    elif torch.compiler.is_dynamo_compiling() and torch._dynamo.config.allow_rnn:
        # PyTorch 2.6 enables native RNN tracing for strict export.
        return model._call_impl(*args, **kwargs)
    if (
        len(args) > 2
        or any(key not in ("x", "y0") for key in kwargs)
        or "forward" in vars(model)
        or "_call_impl" in vars(model)
        or torch.jit.is_tracing()
        or module_hooks._global_forward_hooks
        or module_hooks._global_forward_pre_hooks
        or module_hooks._global_backward_hooks
        or module_hooks._global_backward_pre_hooks
        or any(_hooked(m) for m in model.modules())
        or not _supported(model)
    ):
        return model._call_impl(*args, **kwargs)
    skipped = (*model.decoder.modules(), model.final_layer)
    for module in skipped:
        if "forward" in vars(module) or "_call_impl" in vars(module):
            return model._call_impl(*args, **kwargs)
        installed = module._compiled_call_impl
        if installed is not None:
            from hpu_ops.recurrent import _call as recurrent_call

            if not (
                module is model.decoder.lstm
                and isinstance(installed, functools.partial)
                and installed.func is recurrent_call
                and installed.args == (module, device_type, backend)
            ):
                return model._call_impl(*args, **kwargs)
    return _forward(model, device_type, backend, feature_alignment, *args, **kwargs)


@functools.lru_cache(maxsize=8)
def _feature_alignment(forward):
    # Released Braindecode revisions differ in the sampling grid of the first
    # interpolation, including builds with the same development version number.
    try:
        source = inspect.getsource(forward)
    except (OSError, TypeError):
        return None
    for call in ast.walk(ast.parse(textwrap.dedent(source))):
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "interpolate"
            and call.args
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id == "features"
        ):
            for keyword in call.keywords:
                if keyword.arg == "align_corners" and isinstance(
                    keyword.value, ast.Constant
                ):
                    value = keyword.value.value
                    return value if type(value) is bool else None
    return None


def _install(model, device_type, backend):
    if type(model).__module__ != "braindecode.models.vemg2pose":
        return model
    from braindecode.models.vemg2pose import VEMG2Pose

    if (
        type(model) is VEMG2Pose
        and model._compiled_call_impl is None
        and "forward" not in vars(model)
        and "_call_impl" not in vars(model)
        and _supported(model)
    ):
        feature_alignment = _feature_alignment(type(model).forward)
        if feature_alignment is None:
            return model
        if device_type == "hpu":
            import hpu_ops

            if hpu_ops._lazy():
                return model
            hpu_ops.enable()
        _protect_encoder_outputs(model)
        model._compiled_call_impl = functools.partial(
            _call, model, device_type, backend, feature_alignment
        )
    return model


def compile_vemg2pose(model):
    """Group up to four float32 VEMG2Pose LSTM feedback steps on eager Gaudi.

    Call this once on the original model before training or compiling it. Both regression
    (`model(x)`) and tracking (`model(x, y0)`) use the same parameters as the input model.
    Input and parameter gradients remain available. This requires Braindecode's LSTM
    VEMG2Pose and the hpu-ops recurrent helpers on Gaudi.
    """
    if not hasattr(torch, "hpu") or not torch.hpu.is_available():
        return model
    return _install(model, "hpu", "hpu_backend")

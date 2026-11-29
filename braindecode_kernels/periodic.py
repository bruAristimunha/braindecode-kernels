"""Periodic zero-phase filtering from real numerator and denominator coefficients."""

from __future__ import annotations

from functools import lru_cache

import torch
from torch.nn import functional as F

from . import backend


def _real_fourier_matrix(n):
    transform = torch.fft.fft(torch.eye(n, dtype=torch.float64, device="cpu"))
    real, imag = transform.real, transform.imag
    return torch.cat([torch.cat([real, imag], 1), torch.cat([-imag, real], 1)], 0)


def _weights(b, a, n, device, dtype, native):
    # Evaluate before moving the coefficients. Near DC, canceling denominator
    # terms in a fourth-order Butterworth filter can require float64.
    unit = torch.exp((-2j * torch.pi / n) * torch.arange(n // 2 + 1, dtype=torch.float64, device="cpu"))

    def polynomial(coeffs):
        return sum(c * unit**i for i, c in enumerate(coeffs.double()))

    response = (polynomial(b) / polynomial(a)).abs().square()
    if native:
        # Cast on the CPU so backward copies the gradient back before widening.
        return (response.to(dtype=dtype).to(device),)

    # Linear convolution padded to L >= 2*n-1 can be folded to the n-point
    # circular result. Two power-of-two DFT factors keep plan storage O(n).
    bits = (2 * n - 2).bit_length()
    rows, cols = 1 << (bits // 2), 1 << (bits - bits // 2)
    length = rows * cols
    phase = torch.arange(rows, dtype=torch.float64, device="cpu")[:, None] * torch.arange(cols, device="cpu")
    twiddle = torch.exp((-2j * torch.pi / length) * phase)
    impulse = torch.fft.irfft(response, n=n)
    spectrum = torch.fft.fft(impulse, n=length).reshape(rows, cols).T
    parts = (
        _real_fourier_matrix(rows),
        _real_fourier_matrix(cols),
        twiddle.real,
        twiddle.imag,
        spectrum.real,
        spectrum.imag,
    )
    return tuple(w.contiguous().to(dtype=dtype).to(device) for w in parts)


@lru_cache(maxsize=4)
def _fixed_weights(b, a, n, device, dtype, native):
    # Cached weights may first be requested during inference and later saved
    # for backward. Ordinary detached tensors work in both contexts.
    with torch.inference_mode(False), torch.no_grad():
        return _weights(
            torch.tensor(b, dtype=torch.float64, device="cpu"),
            torch.tensor(a, dtype=torch.float64, device="cpu"),
            n,
            device,
            dtype,
            native,
        )


def _prepare(b, a, n, device, dtype):
    for coefficients in (b, a):
        if (
            coefficients.device.type != "cpu"
            or coefficients.ndim != 1
            or not coefficients.is_floating_point()
            or coefficients.numel() == 0
        ):
            raise ValueError("b and a must be nonempty one-dimensional real floating-point CPU tensors")
    if n <= 0:
        raise ValueError("the time axis must contain at least one sample")
    native = backend.use_native_fft(device)
    if torch.is_grad_enabled() and (b.requires_grad or a.requires_grad):
        return _weights(b, a, n, device, dtype, native)
    # Read the supplied CPU values. Replaced buffers, strict checkpoint loads
    # and writes through tensor or NumPy views all select the current response.
    return _fixed_weights(tuple(b.detach().tolist()), tuple(a.detach().tolist()), n, device, dtype, native)


# Eager-only PyTorch builds can prepare the same CPU weights directly.
if hasattr(getattr(torch, "compiler", None), "disable"):
    _prepare = torch.compiler.disable(_prepare)


def _blocked_filter(x, n, weights):
    row_dft, col_dft, tw_re, tw_im, h_re, h_im = weights
    rows, cols = tw_re.shape
    blocks = F.pad(x, (0, rows * cols - n)).unflatten(-1, (cols, rows))
    phases = blocks.transpose(-1, -2).contiguous()

    # The first factor takes real inputs. Twiddles join the two DFT factors.
    re, im = (phases @ col_dft[:cols]).chunk(2, dim=-1)
    re, im = re * tw_re - im * tw_im, re * tw_im + im * tw_re
    packed = torch.cat((re.transpose(-1, -2), im.transpose(-1, -2)), dim=-1)
    re, im = (packed @ row_dft).chunk(2, dim=-1)

    # Multiply by the spectrum of the zero-padded impulse, then invert both
    # factors. The transposed real DFT matrix is its inverse up to its length.
    filtered = torch.cat((re * h_re - im * h_im, re * h_im + im * h_re), dim=-1)
    re, im = ((filtered @ row_dft.T) / rows).chunk(2, dim=-1)
    re, im = re.transpose(-1, -2), im.transpose(-1, -2)
    untwiddled = torch.cat((re * tw_re + im * tw_im, im * tw_re - re * tw_im), dim=-1)
    linear = ((untwiddled @ col_dft[:cols].T) / cols).transpose(-1, -2).flatten(-2)
    return linear[..., :n] + F.pad(linear[..., n : 2 * n - 1], (0, 1))


def _apply_filter(x, b, a):
    if x.ndim == 0 or not x.is_floating_point():
        raise ValueError("x must be real floating point with a time axis")
    n = x.shape[-1]
    dtype = torch.promote_types(x.dtype, torch.float32)
    weights = _prepare(b, a, n, x.device, dtype)
    work = x.to(dtype=dtype)
    if len(weights) == 1:
        result = torch.fft.irfft(torch.fft.rfft(work, dim=-1) * weights[0], n=n, dim=-1)
    else:
        result = _blocked_filter(work, n, weights)
    return result.to(dtype=x.dtype)


def periodic_zero_phase_filter(x: torch.Tensor, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Apply the periodic squared-magnitude IIR response along the last axis.

    `b` and `a` are the numerator and denominator coefficients on the CPU.
    Supply the original checkpoint precision. The response is evaluated in
    float64 before transfer. The result has the shape, dtype and device of the
    real floating-point input `x`. Input and coefficient gradients propagate.

    Equivalent to multiplying the real Fourier transform of each input window
    by `|B(exp(-iω)) / A(exp(-iω))|²`. The window wraps periodically.
    """
    # The scope surrounds the call that prepares the CPU weights. This keeps
    # AOTAutograd in working precision across the preparation graph break.
    with torch.autocast(device_type=x.device.type, enabled=False):
        return _apply_filter(x, b, a)

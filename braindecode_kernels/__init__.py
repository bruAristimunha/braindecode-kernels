"""Braindecode-oriented portable torch kernels (CUDA / TPU / Gaudi / CPU)."""
from .backend import (
    complex_fft_supported,
    get_backend_name,
    set_fft_preference,
    use_native_fft,
)
from .spectral import analytic_signal, plv, rfft_abs, spectrogram, stft_log_power
from .augment import frequency_shift, ft_surrogate
from .ops import aggregate_trial_predictions, loader_kwargs, renorm
from .spatial import fast_spatial_convs
from .integrate import (
    BRAINDECODE_GATES,
    GateSpec,
    patch_braindecode,
    patch_gates,
    unpatch_braindecode,
    unpatch_gates,
    verify_patched,
)

__version__ = "0.2.2"
__all__ = [
    "complex_fft_supported",
    "get_backend_name",
    "use_native_fft",
    "set_fft_preference",
    "periodic_zero_phase_filter",
    "compile_vemg2pose",
    "fast_spatial_convs",
    "rfft_abs",
    "stft_log_power",
    "analytic_signal",
    "plv",
    "ft_surrogate",
    "frequency_shift",
    "aggregate_trial_predictions",
    "renorm",
    "loader_kwargs",
    "patch_braindecode",
    "unpatch_braindecode",
    "spectrogram",
    "GateSpec",
    "BRAINDECODE_GATES",
    "patch_gates",
    "unpatch_gates",
    "verify_patched",
]


def __getattr__(name):
    # Load compiler-specific modules when their operation is requested.
    if name == "compile_vemg2pose":
        from .vemg2pose import compile_vemg2pose

        globals()[name] = compile_vemg2pose
        return compile_vemg2pose
    if name == "periodic_zero_phase_filter":
        from .periodic import periodic_zero_phase_filter

        globals()[name] = periodic_zero_phase_filter
        return periodic_zero_phase_filter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))

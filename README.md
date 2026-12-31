# braindecode-kernels

Backend-portable, Braindecode-oriented PyTorch operations that run on NVIDIA CUDA, Google TPU, Intel Gaudi and CPU — using only composed pure-torch operations, with no backend-specific kernels.

## What / why

Braindecode models and augmentations rely on a small set of signal operations (FFT magnitudes, Hilbert/analytic signals, phase-locking values, Fourier surrogates, frequency shifts, trial aggregation, weight renorm). Native complex FFT is not available or not reliable on every accelerator — notably Gaudi HPUs via the `hpu-complex` plugin and some XLA paths. This package implements those ops once, in portable torch, and transparently falls back to a real-valued DFT expressed as cached matmuls when native complex FFT does not work on the target device.

## Backends

| Backend | Device type | FFT path | Status |
|---|---|---|---|
| NVIDIA CUDA | `cuda` | native `torch.fft` when probe passes | supported |
| Google TPU | `xla` (torch_xla) | native XLA FFT or DFT matmul fallback | supported |
| Intel Gaudi | `hpu` (hpu-complex plugin) | DFT matmul fallback when complex FFT fails | supported |
| CPU | `cpu` | native `torch.fft` | supported |

## Install

```bash
pip install -e .
# with test dependencies:
pip install -e ".[test]"
```

`torch` is intentionally **not** a hard dependency — install the build matched to your accelerator (CUDA, torch_xla, Gaudi SynapseAI, or CPU) first.

## Gaudi VEMG2Pose training

For Braindecode's two-layer float32 VEMG2Pose LSTM on eager Gaudi, call `compile_vemg2pose` before training or compiling the model. It groups up to four decoder steps, including the output projection and pose feedback. Install a version of hpu-ops that includes the recurrent helpers. [hpu-ops recurrent support](https://github.com/bruAristimunha/hpu-ops/pull/147)

```python
from braindecode_kernels import compile_vemg2pose

model = compile_vemg2pose(model.to("hpu"))
prediction = model(emg)                 # regression
prediction = model(emg, initial_pose)   # tracking
```

The helper updates the supplied model in place and keeps its parameters and state-dict keys. It uses the feature interpolation of the installed Braindecode release. Older encoders with an in-place ReLU receive a contiguous convolution result before that activation. Hooks, feature extraction, autocast and direct calls to `model.forward` or `model.tracking_forward` use Braindecode's call path.

## Faster spatial convolutions

`fast_spatial_convs` speeds up the first layers of Braindecode's `ShallowFBCSPNet`, `Deep4Net` and `EEGNet` for recordings with many channels, on any backend that can be timed. Whether a rewrite is faster depends on the device, channels, kernel length and batch size, so it is timed on a batch of yours and used only where it wins.

```python
from braindecode_kernels import fast_spatial_convs

model = fast_spatial_convs(model.to("cuda"), x)  # x: one training batch
```

Training steps and inference are timed separately, and batches of another shape run as before (call it again with one to measure it too). Outputs, gradients and batch-norm statistics change by rounding only; parameters and state-dict keys do not change. Set the `braindecode_kernels.spatial` logger to `INFO` to see the timings.

Training steps on an Apple laptop (torch 2.15, 1000 samples, batch 16, 128 channels; CPU with 4 threads, which was not idle):

| Model | CPU | Apple GPU |
|---|---|---|
| ShallowFBCSPNet | 92 → 12 ms | 349 → 5 ms |
| Deep4Net | unchanged (the rewrite is slower) | 75 → 3 ms |
| EEGNet | 192 → 148 ms | 102 → 7 ms |

CUDA and Gaudi are not measured here. The rewrites come from pull requests to Braindecode by [molinzhao27](https://github.com/braindecode/braindecode/pull/2120) (`CombinedConv`) and [manobhisriram](https://github.com/braindecode/braindecode/pull/2017) (`EEGNet`, reusing MSVTNet's spatial-first form, which needs Braindecode 2.1 or newer).

## Usage

```python
import torch
from braindecode_kernels import (
    analytic_signal, rfft_abs, stft_log_power, plv,
    ft_surrogate, frequency_shift,
    aggregate_trial_predictions, renorm, loader_kwargs,
    get_backend_name,
)

x = torch.randn(8, 22, 1000)          # (batch, channels, time)
print(get_backend_name(x.device))     # e.g. "cpu-native-fft"

mag = rfft_abs(x)                      # |rFFT| along time
analytic = analytic_signal(x)          # Hilbert analytic signal
phase_lock = plv(x, dim=0)             # PLV across trials
logp = stft_log_power(x, n_fft=256, hop=64)

phase = torch.zeros_like(x)            # Hermitian-symmetric phase noise in practice
surrogate = ft_surrogate(x, phase, phase_noise_magnitude=0.5)
shifted = frequency_shift(x, shift=2.0, sfreq=250.0)

trial_preds = aggregate_trial_predictions(window_preds, i_window_in_trial, n_trials)
w = renorm(weight, maxnorm=1.0, dim=0)
dl_kwargs = loader_kwargs()
```

### SensingDynamics periodic lowpass

`periodic_zero_phase_filter(x, b, a)` computes the lowpass input accepted by SensingDynamics. It evaluates the numerator `b` and denominator `a` on the CPU in float64, then filters the signal on its device. Each window has periodic boundaries. Preserve the CPU coefficients from the original checkpoint before moving the model to the accelerator.

```python
import torch
from braindecode_kernels import periodic_zero_phase_filter

# model is a SensingDynamics instance loaded from its CPU checkpoint.
state = model.state_dict()
b = state["lowpass.b_coeffs"]
a = state["lowpass.a_coeffs"]
model = model.to("hpu")

def predict(x):
    return model(x, x_lowpass=periodic_zero_phase_filter(x, b, a))

predict = torch.compile(predict, backend="hpu_backend", dynamic=False)
```

Use the default `fullgraph=False` when compiling this call. The CPU cache lookup runs between graphs. Pass the new CPU coefficient pair after loading another checkpoint. The filter derives weights for the input length and retains up to four fixed responses across coefficient values, lengths, devices and working dtypes. Trainable coefficients build a differentiable response for each call. The real-valued fallback factors the Fourier transforms of a zero-padded linear convolution into smaller real matrix products and folds the result to the original window. Its cached weights grow linearly with the window length.

On Gaudi2 with PyTorch 2.6 and SynapseAI 1.21.4, compiled FP32 training matched the CPU input gradient and all 23 parameter gradients at batch 32 with 480 samples, and at batch two with 10,167 samples. At batch 32 with 10,167 samples, 22 of 23 parameter gradients passed the 0.001 normalized-error criterion. The third convolution’s bias reached 0.00155. A matched control with an externally filtered CPU input gave the same bias discrepancy, about 2.36e-10 in absolute value. The input-gradient relative L2 error was 3.21e-6. At that batch and length one prepared Adam step took 367 ms versus 241 ms for stock, whose input-gradient error was 0.904. Mixed-precision training showed larger model-level differences. At 480 samples BF16 autocast produced 2.2% relative input-gradient error even when the network received the CPU-filtered input. At 479 samples unscaled FP16 training produced zero input gradients on the same fixture.

## Library integration (agnostic gate patching)

Backend plugins should not embed library-specific code, so the
patching machinery here is generic. A library's device gates are
declared as data — `GateSpec(module, attribute, kind)` with kind
`"input"` (tensor preparation that may copy to CPU) or `"predicate"`
(per-tensor "use the fallback" decision) — and one engine does the
work for any library:

```python
from braindecode_kernels import GateSpec, patch_gates, verify_patched

gates = [GateSpec("mylib.functional", "prepare_input", "input"),
         GateSpec("mylib.fallback", "needs_fallback", "predicate")]
report = patch_gates(gates)          # report["rebound"]: what took effect
verify_patched("mylib.models.some_model", "prepare_input")
```

Input gates keep the default float32 preparation on-device and delegate
other requested dtypes to the original function. Braindecode uses this
route for the float64 recursion in its filter bank. Predicate gates
return False when the FFT probe succeeds and otherwise call the
original predicate. Because models often bind gate functions by
name at import, patching rebinds every already-imported module
attribute still pointing at the original; modules imported later get
the patched function from the defining module. Re-calling with a
different configuration raises — `unpatch_gates()` first, so A/B runs
never silently keep the first setup.

Braindecode is the bundled preset (`BRAINDECODE_GATES`):

```python
import braindecode_kernels
braindecode_kernels.patch_braindecode()   # after hpu_complex.enable() on Gaudi
```

Call it before creating models. The longer-term fix is upstream: if
Braindecode replaces its `device.type == "hpu"` literals with a
registerable FFT-capability probe, this preset becomes a thin
registration shim and the patching engine is only needed for
libraries without such a hook.

## How backend selection works

`complex_fft_supported(device)` runs a tiny cached probe — an 8-point `rfft`/`irfft` on the device inside `try/except` (materialised so lazy XLA/HPU backends actually execute it). If it succeeds, `torch.fft` is used. If it raises, every FFT in the package is computed from a cached real DFT basis: cos/sin matrices cached per `(n, device, dtype)`, applied with real matmuls on `(real, imag)` pairs — operations every backend supports. `get_backend_name(device)` reports e.g. `cuda-native-fft`, `gaudi-hpu-dft-matmul`. Moving a tensor to a new device needs no code change.

Native FFT existing is not always native FFT being fast: on Gaudi, a plugin FFT can be correct but far slower than the DFT matmul at EEG shapes, so `use_native_fft(device)` — the decision every op and gate actually uses — defaults to the fallback for `hpu` even when the probe passes. Override with `set_fft_preference("hpu", "native")`. Magnitude, power and PLV are computed from `(real, imag)` pairs (`sqrt(re² + im²)`), never by building a complex tensor, so they stay on-device where `torch.complex` would silently round-trip through the CPU. The DFT basis reduces phase indices modulo `n` in integers, keeping the fallback at ~1e-6 relative error even at n=6000.

## Limits

- The DFT fallback is O(n²) in time and memory per transform length; it is a correctness fallback, not a performance path, and the cached basis costs `2·n²` elements per length/device/dtype.
- `stft_log_power` uses no centering/padding (`center=False` framing) and returns `log10(power + 1e-10)`; it does not replicate torchaudio's reflect padding or dB scaling.
- `ft_surrogate` takes a caller-supplied phase tensor (braindecode samples its own internally); callers should supply Hermitian-symmetric phases for real outputs, as braindecode does.
- Ops are tested on CPU against scipy/torch/braindecode oracles; CUDA/TPU/Gaudi execution follows from the composed-ops design but is not exercised in CI here.

## License

Apache-2.0. See `LICENSE`.

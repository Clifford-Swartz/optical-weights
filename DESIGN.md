# optical-weights: design contract (Stage 1 simulation)

Source plan: `../stage1-simulation-plan.md`. This file pins the conventions and module APIs so modules can be
built in parallel and still fit together. Section numbers like (§5.2) refer to the plan.

If you must deviate from this contract, keep the deviation small, document it in the module docstring, and
list it in your final report. **Do not edit DESIGN.md** (the orchestrator owns it). `owc/config.py`,
`owc/metrics.py`, `owc/utils.py` are shared: you may *append* fields with defaults or helper functions, never
rename or remove.

---

## 0. Environment and how to run things

* All Python runs in **WSL Ubuntu-24.04** with the venv `/root/venvs/owc` (torch 2.9.1+rocm6.4, GPU = AMD RX 7900
  XTX 24 GB, exposed as `cuda`). Windows Python has no ROCm torch; never use it.
* From Git Bash (the Bash tool), from the repo root `C:\Users\Black Mamba\Desktop\Projects\Light\optical-weights`:
  ```
  scripts/wsl python -m pytest -q tests/test_propagation.py
  scripts/wsl python -m owc.runner configs/smoke.yaml
  ```
  From PowerShell: `.\scripts\wsl.ps1 python -m pytest -q`. The wrapper cds to the repo, activates the venv,
  sets `PYTHONPATH`. Pipe output through `| tr -d '\r'` if lines look garbled.
* Installed: numpy 2.5, scipy 1.18, pandas 3, pyarrow, matplotlib, pytest, **transformers 5.x** (v5 API:
  `dtype=` not `torch_dtype=`), datasets 5, safetensors, huggingface_hub 2, accelerate, gdstk 1.0, torcwa 0.1.4.
  `pip install` into the venv only if essential: `scripts/wsl pip install -c /root/venvs/owc/constraints.txt <pkg>`
  (the constraints file pins torch; never let pip replace torch).
* The GPU is shared by several agents at once. Keep unit tests small (< 2 GB GPU memory, < 60 s each; mark
  anything longer `@pytest.mark.slow`). Do not start long GPU jobs during the build phase.
* HF cache lives in WSL `~/.cache/huggingface`. Repo-local data caches go in `data/` (gitignored).
* Measured week-1 FFT throughput (complex64, 7900 XTX): 1152^2: 0.15 ms, 2304^2: 0.68 ms, 4096^2: 2.08 ms per
  2-D transform (batched). Round-trip error ~1.5e-6.

## 1. Physical conventions (binding)

* Units SI (metres, radians). Design wavelength `cfg.wavelength` (default 940 nm). Pitch `cfg.pitch = pitch_wl * wavelength`.
* Time convention `exp(-i w t)`: a forward-propagating plane wave is `exp(+i k z)`. A converging thin lens is
  `exp(-i pi r^2 / (lambda f))`.
* **Field grid.** Square, `n = P * oversample * pad_factor` samples per side, spacing `dx = pitch / oversample`.
  Arrays are indexed `[..., row(y), col(x)]`. The P x P plate region occupies samples
  `[off, off + P*oversample)` on both axes, `off = (n - P*oversample) // 2` (`cfg.plate_offset`).
  Plate pixel `(i, j)` covers samples `off + i*os ... off + (i+1)*os - 1` (rows) and likewise for columns
  (nearest-neighbour upsampling, `os = oversample`).
* **Propagation** (band-limited angular spectrum, Matsushima & Shimobaba 2009):
  `H(fx, fy) = exp(i 2 pi d (sqrt(1/lambda^2 - fx^2 - fy^2) - 1/lambda))` for propagating, in-band frequencies;
  `0` for evanescent (`fx^2 + fy^2 >= 1/lambda^2`) and out-of-band ones. Band limit (when `band_limit`):
  `|fx| <= u_lim` and `|fy| <= u_lim`, `u_lim = 1 / (lambda * sqrt((2 d / L)^2 + 1))`, `L = n * dx`.
  The carrier `exp(i 2 pi d / lambda)` is **dropped** (a global phase, equivalent to a reference-phase offset;
  keeps float32 accurate). Compute the exponent in float64, then cast. For even n, zero the Nyquist row and
  column of H (keeps the operator complex-symmetric = reciprocal). FFTs use `norm="ortho"` so propagation is
  unitary on the in-band subspace. Frequencies from `torch.fft.fftfreq(n, d=dx)` (unshifted order).
* **Gaps** `cfg.gaps()` = K+1 distances `[d0, d1, ..., dK]`: input plane -> plate 1, plate k -> plate k+1,
  plate K -> detector plane. Natural unit `d_unit = P * pitch^2 / lambda`.
* **Aperture.** At every plate, the field outside the plate region is multiplied by 0 (opaque mount). Light that
  leaves the plate region is lost; this is part of the efficiency.
* **Plate transmission.** `t_k = exp(i * phi_fab)` inside the plate region, where `phi_fab` is the quantised
  phase (+ fabrication errors, see `DeviceDraw`). Phase levels: `Delta = 2 pi / L`, level index
  `l = round(phi / Delta) mod L`, quantised phase `q(phi) = Delta * round(phi / Delta)`.
  Quantisation blend with straight-through estimator: `phi_used = phi + beta * (q(phi) - phi).detach()`;
  `beta` in [0, 1] is set by the compiler (0 = continuous, 1 = fully quantised). `levels == 0` -> continuous.
* **Input encoder** (§3.1). N logical inputs. `lift(x)` maps x (B, N) to the lifted input z (B, N_lift):
  * `encoding="signed"`: `N_lift = N`, `z = x`. Basis function `b_j` = top-hat on macro-pixel j.
  * `encoding="pair"` (glass mode, "signed via a fixed pi-step pixel pair"): `N_lift = 2N`,
    `z = [relu(x), relu(-x)]`. `b_j` (A rail) has phase 0, `b_{N+j}` (B rail) carries the fixed pi step,
    i.e. amplitude -1. Target lift: `target_lift(W) = [W, -W]` so that `y = W x` exactly when the optics
    reproduces the lifted target. `pair_layout="interleaved"`: cell j split into left half (A) and right half
    (B); `"split"`: A rails on the left half-plane, B rails on the right half-plane.
  * Macro-pixel lattice: `g = ceil(sqrt(N_cells))` cells per side (square) or hex (odd rows offset by half a
    cell); `cell = P // g` plate pixels; macro-pixel side `max(1, round(cell * in_fill))` pixels, centred in its
    cell; the whole lattice is centred in the plate region. Ordering row-major (`j = row * g + col`).
  * Every basis function has **unit energy** on the field grid (`sum |b_j|^2 = 1`), and basis functions do not
    overlap, so `||u0||^2 = ||z||^2` for real z.
* **Detector** (§3.1, homodyne). M outputs, regions laid out like the encoder cells (`out_fill`,
  `out_arrangement`). Reference mode for region k: `r_k = exp(i ref_phase) / sqrt(n_k)` on the n_k samples of
  region k, 0 elsewhere. Complex mode amplitude `c_k = sum_p u_p * conj(r_k[p])` (times `exp(-i*offset)` for a
  reference-phase error). Output `y_k = Re(c_k)`. `|c_k|^2` is the power coupled into the detected mode.
* **Effective matrix** (§3.2). `W_opt[k, j] = y_k(z = e_j)` (M x N_lift), extracted with batched unit-vector
  probes. Complex version `C[k, j] = c_k(e_j)`, `W_opt = Re(C)`. The optics is linear in z, so
  `system(z) == z @ W_opt.T` (tested).
* **Scale.** The optics is passive, `||C||_2 <= 1`. The detector gain s maps it back: target `s * W_opt ~ W_lift`.
  `s` is the closed-form least-squares scale (`owc.metrics.optimal_scale`) unless `gain="per_channel"`.
* **Efficiency** (§3.3), logged every run:
  * `eta = E||c||^2 / E||u0||^2`: fraction of input optical power coupled into the detected modes;
  * `eta_signal = E||y||^2 / E||u0||^2`: the part landing in the measured quadrature;
  * `eta_plane = E||u_out||^2 / E||u0||^2`: power reaching the detector plane at all.
  Use activation inputs when available, else Gaussian.

## 2. Module map and ownership

| File | Owner (build agent) | Purpose |
|---|---|---|
| `owc/config.py`, `owc/metrics.py`, `owc/utils.py` | orchestrator (append-only for others) | configs, metrics, helpers |
| `owc/propagate.py` | core | angular spectrum, transfer-function cache, adjoint |
| `owc/encode.py` | core | layouts, Encoder (signed / pair), DAC-free ideal encoding |
| `owc/detect.py` | core | Detector (homodyne regions) |
| `owc/system.py` | core | quantiser, DeviceDraw, PlateStack, OpticalSystem (architecture A) |
| `tests/conftest.py`, `tests/test_propagation.py`, `tests/test_linearity.py`, `tests/test_gradients.py`, `tests/test_encode_detect.py`, `tests/test_system.py` | core | correctness tests (§10) |
| `scripts/bench_fft.py`, `reports/fft_benchmark.md` | core | ROCm FFT benchmark (week 1) |
| `owc/baselines.py`, `tests/test_baselines.py` | baselines | INT-k RTN g128, GPTQ, baseline table, equivalent bits |
| `owc/matrices.py`, `models/extract.py`, `models/swap.py`, `models/__init__.py`, `tests/test_models.py` | models | matrix loading (synthetic + HF), activation capture, layer swap, perplexity |
| `owc/runner.py`, `owc/queue.py`, `owc/report.py`, `owc/export_gds.py`, `configs/*.yaml`, `tests/test_gds.py`, `tests/test_runner.py`, `README.md`, `.gitignore`, `scripts/overnight.*` | infra | sweeps, run dirs, resume, reports, GDS |
| `owc/compile.py`, `owc/tiling.py`, `tests/test_compile.py` | compile | objectives, QAT, annealing, WFM init, tiling |
| `owc/noise.py`, `tests/test_noise.py` | noise | device draws, dynamic noise, Monte Carlo |
| `owc/archs/*.py`, `tests/test_archs.py` | archs | A wrapper, B SVD split, C low-rank+residual, D Fourier |
| `owc/bench.py`, `tests/test_bench.py` | bench | SLM + DMD + camera emulation, G4 |
| `owc/rigorous/*.py`, `tests/test_rigorous.py` | rigorous | RCWA spot checks, pitch validity (§8.3) |

`owc.*` must not import transformers/datasets at module import time (only `models/` and `owc/matrices.py`
inside functions).

## 3. Core API (owc/propagate.py, encode.py, detect.py, system.py)

```python
# owc/propagate.py
def transfer_function(n: int, dx: float, d: float, wavelength: float, band_limit: bool = True,
                      device=None, dtype=torch.complex64) -> Tensor            # (n, n), fftfreq order
def propagate(u: Tensor, H: Tensor) -> Tensor                                # u (..., n, n) complex
def propagate_adjoint(u: Tensor, H: Tensor) -> Tensor                        # uses conj(H)
class Propagator:                                                           # caches H
    def __init__(self, n: int, dx: float, wavelength: float, band_limit=True, device=None, dtype=torch.complex64)
    def H(self, d: float, wavelength: float | None = None) -> Tensor
    def __call__(self, u: Tensor, d: float, wavelength: float | None = None) -> Tensor
    def adjoint(self, u: Tensor, d: float, wavelength: float | None = None) -> Tensor

# owc/encode.py
@dataclass
class Rect: r0: int; c0: int; h: int; w: int          # plate-pixel coords relative to plate region top-left
def lattice(count: int, P: int, fill: float, arrangement: str = "square") -> list[Rect]
class Encoder(nn.Module):
    def __init__(self, cfg: OpticsConfig, N: int, device=None)
    N: int; N_lift: int; rects: list[Rect]           # rects per lifted input
    def lift(self, x: Tensor) -> Tensor                # (B, N) real -> (B, N_lift)
    def target_lift(self, W: Tensor) -> Tensor         # (M, N) -> (M, N_lift)
    def forward(self, z: Tensor, gain: Tensor | None = None) -> Tensor   # (B, N_lift) -> (B, n, n) complex
    def basis(self) -> Tensor                          # (N_lift, n, n) dense, tests/small grids only

# owc/detect.py
class Detector(nn.Module):
    def __init__(self, cfg: OpticsConfig, M: int, device=None)
    M: int; rects: list[Rect]
    def forward(self, u: Tensor, ref_offset: float = 0.0, return_complex: bool = False) -> Tensor  # (B, M)
    def modes(self) -> Tensor                          # (M, n, n) reference modes r_k (dense)

# owc/system.py
def quantize_phase(phi: Tensor, levels: int, beta: float) -> Tensor   # STE blend (levels == 0 -> phi)
def level_indices(phi: Tensor, levels: int) -> Tensor                 # uint8/int64 in [0, L)

@dataclass
class DeviceDraw:                       # one fabricated / assembled device; None = ideal
    phase_noise: Tensor | None = None   # (K, P, P) rad, added after quantisation
    level_offsets: Tensor | None = None # (L,) rad, added by level index
    shifts: Tensor | None = None        # (K, 2) plate shift (dy, dx) in plate pixels
    rotations: Tensor | None = None     # (K,) rad about the plate centre
    gap_scale: Tensor | None = None     # (K+1,) multiplies each gap
    wavelength: float | None = None     # operating wavelength; plate phase scales by lambda_design/lambda
    edge_sigma_px: float = 0.0          # Gaussian blur of the etch-depth map, sigma in plate pixels
    enc_gain: Tensor | None = None      # (N_lift,) complex per-input static gain
    ref_offset: float = 0.0             # static reference phase error (rad)
    plate_fn: Callable | None = None    # bench hook: (k, phi_fab_samples (P*os, P*os) real) -> complex transmission
    stack_draws: list | None = None     # multi-stack archs: one DeviceDraw per PlateStack (else shared)

class PlateStack(nn.Module):
    def __init__(self, cfg: OpticsConfig, K: int | None = None, gaps: list[float] | None = None,
                 device=None, init: str = "random", init_scale: float = 1.0, generator=None)
    phases: nn.Parameter                 # (K, P, P) real, unconstrained (wrapped mod 2 pi when used)
    beta: float                          # quantisation blend, default 1.0
    grad_checkpoint: bool                # default False
    def transmission(self, k: int, draw: DeviceDraw | None = None) -> Tensor   # (n, n) complex, aperture applied
    def forward(self, u0: Tensor, draw: DeviceDraw | None = None) -> Tensor     # field at the output plane
    def forward_planes(self, u0, draw=None) -> list[Tensor]   # K fields incident on each plate + output field
    def backward_planes(self, v_out, draw=None) -> list[Tensor] # adjoint fields just after each plate (for WFM)
    def quantized_levels(self) -> Tensor # (K, P, P) uint8

class OpticalSystem(nn.Module):          # architecture A (also the protocol every arch implements)
    def __init__(self, cfg: OpticsConfig, N: int, M: int, device=None, generator=None,
                 init: str = "random", init_scale: float = 1.0)
    cfg; N; M; N_lift; encoder: Encoder; stack: PlateStack; detector: Detector
    def lift(self, x) -> Tensor
    def target_lift(self, W) -> Tensor
    def forward(self, z, draw=None, return_complex=False) -> Tensor        # (B, M)
    def field_out(self, z, draw=None) -> Tensor                           # (B, n, n)
    @torch.no_grad()
    def effective_matrix(self, draw=None, complex=False, chunk=64) -> Tensor   # (M, N_lift)
    @torch.no_grad()
    def efficiency(self, z, draw=None) -> dict                          # eta, eta_signal, eta_plane
    def phase_parameters(self) -> list[nn.Parameter]
    def set_quant_beta(self, beta: float) -> None
    def set_grad_checkpoint(self, on: bool) -> None
    def quantized_levels(self) -> list[Tensor]                          # one (K, P, P) uint8 per stack
    def describe(self) -> dict                                          # n, dx, gaps, d_unit, macro-pixel/detector sizes
```

DeviceDraw application order per plate k (implemented in `PlateStack.transmission`):
1. `phi_q = quantize_phase(phi_k, L, beta)`; wrap to [0, 2 pi) (this is the etch depth in phase units).
2. `+ level_offsets[l]` (l = level index, only if levels > 0) `+ phase_noise[k]`.
3. `* (lambda_design / lambda_operating)` (depth fixed, phase scales with 1/lambda; dispersion ignored).
4. Upsample to samples (nearest, os x os); Gaussian blur with sigma `edge_sigma_px * os` samples (depth map).
5. `t = plate_fn(k, phi) if plate_fn else exp(i phi)`; embed into the n x n grid, zero outside the plate.
6. Shift / rotate t about the plate centre by resampling (bilinear on real and imaginary parts, zeros outside).
Gaps use `gap_scale`; propagation uses the operating wavelength. `enc_gain` multiplies z columns before
encoding; `ref_offset` goes to the detector.

## 4. Other module APIs

```python
# owc/baselines.py
def quantize_rtn(W, bits: int, group_size: int = 128, sym: bool = False) -> Tensor
def hessian(X) -> Tensor                                     # X^T X / n, float64
def quantize_gptq(W, H, bits: int, group_size: int = 128, damp: float = 0.01, act_order: bool = False,
                  block_size: int = 128, sym: bool = False) -> Tensor
def baseline_table(W, X_eval=None, X_calib=None, rtn_bits=(2, 3, 4, 5, 6, 8), group_size=128) -> dict
    # {"rtn": {bits: {"fro": e, "act": e|None}}, "gptq4": {"fro","act"}, "gptq3": {...},
    #  "int4_rtn": {...}, "int3_rtn": {...}}   errors with fit_scale=False
def equivalent_bits(err: float, table: dict, metric: str = "fro") -> float

# owc/matrices.py
@dataclass
class MatrixBundle: W: Tensor; X_train: Tensor | None; X_eval: Tensor | None; meta: dict
def load_matrix(spec: MatrixSpec, device=None) -> MatrixBundle     # W float32 (M, N); X (n, N) float32

# owc/compile.py
@dataclass
class CompileResult:
    system: nn.Module; W: Tensor; W_target: Tensor; scale: float | Tensor
    metrics: dict; history: list[dict]; pruned: bool; W_opt: Tensor; C_opt: Tensor
def compile_matrix(W, optics: OpticsConfig, ccfg: CompileConfig, X_train=None, X_eval=None,
                   arch: str = "A", arch_params: dict | None = None, noise: NoiseConfig | None = None,
                   baseline_err: float | None = None, device=None, run_dir=None, log=print) -> CompileResult
def evaluate(system, W, X_eval=None, gain: str = "global", draw=None) -> dict
    # matrix_err, act_err (if X_eval), scale, eta, eta_signal, eta_plane, imag_frac

# owc/tiling.py
def split_tiles(M: int, N: int, tile: int) -> list[tuple]    # (r0, c0, m, n)
def compile_tiled(W, tile, optics, ccfg, X_train=None, X_eval=None, arch="A", **kw) -> TiledResult

# owc/noise.py
def sample_draw(noise: NoiseConfig, system, generator: torch.Generator, scale: float = 1.0) -> DeviceDraw
def apply_dac(z: Tensor, bits: int) -> Tensor
class DetectorNoise:  # photon scale + ADC range calibrated on clean outputs
    def __init__(self, noise: NoiseConfig, c_calib: Tensor)
    def __call__(self, c: Tensor, generator) -> Tensor         # complex (B, M) -> noisy real (B, M)
def monte_carlo(system, W, X_eval, noise: NoiseConfig, draws: int, generator, gain="global") -> dict
    # {"per_draw": [...], "matrix": summarize_mc, "act": summarize_mc}

# owc/archs/__init__.py
def build_system(arch: str, optics: OpticsConfig, M: int, N: int, W=None, arch_params=None,
                 device=None, generator=None, init="random", init_scale=1.0) -> nn.Module
# optional hook on systems: system.prepare(W_target, X_train, ccfg, log) -> None  (B uses it for block pre-fit)
# owc/archs/lowrank.py
def compile_lowrank(W, optics, ccfg, X_train=None, X_eval=None, rank=64, residual_bits=4,
                    inner_arch="A", **kw) -> CompileResult

# owc/export_gds.py
def export_plate_gds(levels: np.ndarray, L: int, pitch: float, path, wavelength: float,
                     n_material: float = 1.4507, cell_name: str = "PLATE") -> dict
def export_phase_png(levels: np.ndarray, L: int, path) -> None        # 16-bit grayscale

# models/swap.py
class MatrixLinear(nn.Module)   # y = x @ W_eff.T (+ bias); for INT4/GPTQ baselines
class OpticalLinear(nn.Module)  # tiles of complex effective matrices + scales + encoding + dynamic noise
def swap_layer(model, layer: int, modules: dict[str, nn.Module]) -> dict      # returns originals
def perplexity(model, tokenizer, seq_len=1024, max_windows=None, split="test", device=None) -> float
```

## 5. Run directory layout (runner)

`runs/<sweep>/<config_hash>/`: `config.yaml` (resolved), `provenance.json` (source hash, git commit, torch,
device), `metrics.json` (final metrics + baselines + gate flags), `history.parquet` (eval curve),
`mc.parquet` (per-draw noise results), `phases.npy` (continuous, float32), `levels.npy` (uint8),
`scale.json`, `layout.json` (`system.describe()`), `plots/*.png`, optional `gds/`, `ckpt.pt` while running,
`DONE` when complete. A run with `DONE` is skipped; a run with `ckpt.pt` resumes.

## 6. Gates (§2), as computed by the runner/report

* G1: `act_err <= int4_rtn.act` (activation objective) or `matrix_err <= int4_rtn.fro` (matrix objective),
  noise-free, on a real matrix (SmolLM2-135M q_proj 576x576). Both metrics are always reported.
* G2: Monte Carlo (>= 32 draws) median error `<= 1.5 * int4_rtn` (same metric).
* G3: perplexity increase with one full layer optical `<=` increase with that layer INT4-RTN.
* G4: bench-mode error `<= 2 *` glass-mode error for the same matrix.

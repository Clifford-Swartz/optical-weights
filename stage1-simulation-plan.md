# Stage 1: Optical Weight Compiler (Simulation)

**Project:** Hardwired optical inference: LLM weights as etched phase plates
**Stage:** 1 of 6, software only
**Hardware:** Desktop, AMD RX 7900 XTX (24 GB), PyTorch on ROCm
**Cost:** $0
**Date:** 2026-10-19

---

## 1. The question this stage answers

Can a stack of passive phase plates, driven by a coherent input array and read by homodyne detectors, reproduce a **pretrained** weight matrix closely enough that the model doesn't notice?

"Closely enough" means the optical matrix error is no worse than the error from ordinary 4-bit quantization of the same matrix, and stays that way under realistic fabrication and detector noise.

Everything downstream (bench, glass, custom arrays, the full-scale cost tally) depends on the answer. Stage 1 also produces the **numbers the cost tally currently guesses**:
- Plates per matrix.
- Pixels per weight.
- Phase levels needed.
- Optical efficiency (photon budget).
- Fab tolerance.

---

## 2. Gate to Stage 2

All four must pass:

| # | Criterion | Target |
|---|---|---|
| G1 | Compiled matrix error on at least one real projection matrix (SmolLM2-135M `q_proj`, 576×576) | Relative error ≤ INT4 round-to-nearest error of the same matrix |
| G2 | Same, under Monte Carlo fab and detector noise (section 7) | Median error ≤ 1.5× INT4 error |
| G3 | One full transformer layer of SmolLM2-135M replaced by simulated optics | Perplexity increase ≤ the INT4-RTN increase for that same layer |
| G4 | Bench-mode simulation (SLM + DMD + camera parameters) | Predicts G1 within 2× so Stage 2 can test it |

If G1 fails at every plate count and pixel budget swept, stop and redesign the architecture (section 4, options B and C) before buying any hardware.

---

## 3. Physical model

### 3.1 System

```
input encoder ──d0──► plate 1 ──d1──► plate 2 ── … ──► plate K ──dK──► detector plane
 (complex field)                                                      (+ reference beam)
```

- **Input encoder:** N inputs mapped to N macro-pixels on the input plane. Each macro-pixel carries a complex amplitude.
  - Glass mode: signed via a fixed π-step pixel pair.
  - Bench mode: DMD binary pixels grouped per macro-pixel.
- **Plates:** K phase-only masks, P×P pixels, each pixel's phase quantized to L levels in [0, 2π).
- **Propagation:** free space between plates, distance d_k.
- **Detectors:** M regions on the output plane, one per output. Homodyne readout with a reference beam returns Re(E · e^{-iθ_ref}) integrated over each region.

### 3.2 Math

Field after the input plane: `u0 = E(x)`. E is linear in x (macro-pixel layout, encoding).

Through the stack:

```
u_{k} = diag(exp(i·φ_k)) · H(d_{k-1}) · u_{k-1},    k = 1..K
u_out = H(d_K) · u_K
y_k   = Re( Σ_{p ∈ region k} u_out[p] · conj(r[p]) )        (homodyne, reference r)
```

H(d) is angular-spectrum propagation:

```
H(d) u = IFFT2( FFT2(u) · exp(i·2π·d·sqrt(1/λ² − fx² − fy²)) )   (evanescent terms zeroed)
```

This is exact scalar diffraction, not paraxial. It's needed because pixel-scale features diffract at wide angles.

The whole system is linear in x, so it defines an effective matrix:

```
y = W_opt · x,     W_opt = Re( D · T(φ) · E ),     T(φ) = H(d_K) Π_k diag(e^{iφ_k}) H(d_{k-1})
```

**Goal:** choose φ_1..φ_K (quantized) so that `s · W_opt ≈ W`, where s is a global scale absorbed into the detector gain.

### 3.3 Physical limits to track, not hide

- **Passivity.** T is lossy-unitary (singular values ≤ 1). Large singular-value spread in W forces most light into rejected modes, which shows up as low **optical efficiency** η. Log η for every run. It sets the laser power line in the tally.
- **Scalar validity.** Scalar diffraction is accurate for pixels ≳ λ. The cost tally assumed λ/2 pixels (0.47 µm at 940 nm). Stage 1 must check how much density survives at sub-λ pixels (section 8.3). This is a direct input to the glass-area line.

---

## 4. Architectures to compare

| Option | Structure | Why try it |
|---|---|---|
| **A. Multi-plate diffractive** (default) | K free phase plates | Most flexible; fewest assumptions |
| **B. SVD split** | W = U·Σ·Vᵀ; U and V each compiled as a diffractive unitary, Σ as an amplitude mask between them | Unitaries match passive optics; Σ is the only lossy part, so η is predictable |
| **C. Low-rank + residual** | Top-r singular subspace optical, residual quantized and digital | Fallback if A and B can't hit G1 at full rank |
| **D. 4f with Fourier masks** | Lens Fourier transforms around phase masks | Convolution-shaped; included as a baseline, expected to lose on dense matrices |

**Tiling.** A large W (6144×6144 at full scale) is split into tiles, each its own optical block, and the tile outputs are summed electronically. Stage 1 sweeps the tile size to find the error-versus-cost knee.

---

## 5. Compiler

### 5.1 Two objectives (run both)

1. **Matrix fit.** `L = ‖ s·W_opt − W ‖_F² / ‖W‖_F²`. Treats every input direction equally.
2. **Activation fit (preferred).** `L = E_x ‖ s·W_opt·x − W·x ‖² / E_x ‖W·x‖²`, with x drawn from **real activations** captured from the model on a text sample. This only spends accuracy where the model's inputs actually live, the same idea as GPTQ and AWQ. It is expected to beat matrix fit.

### 5.2 Quantization-aware phase training

- Optimize continuous φ with Adam. Apply phase quantization in the forward pass with a straight-through estimator, and anneal from continuous to L levels over training.
- Inject noise during training (section 7) so the solution sits in a flat region that survives fab error. This is QAT applied to glass.

### 5.3 Initialization

- **Option A:** random phases, or a Gerchberg–Saxton-style warm start per output region.
- **Option B:** initialize each unitary from a Clements/Reck decomposition mapped to plates where possible.

### 5.4 Outputs per compile

- Phase maps φ_1..φ_K (quantized), as `.npy` plus 16-bit PNG.
- Scale s, efficiency η, layout (macro-pixel and detector region maps).
- A **mask file export** (GDSII via `gdstk`) for each plate, so the best result can go straight to a nanofab in Stage 3.

---

## 6. Test matrices

| Source | Matrices | Use |
|---|---|---|
| Synthetic | Random Gaussian, random orthogonal, rank-limited, heavy-tailed singular spectrum | Debug, capacity curves |
| **SmolLM2-135M** (hidden 576, intermediate 1536, 30 layers) | `q/k/v/o_proj`, `gate/up/down_proj` | G1–G3; small enough for full-layer swaps |
| Llama-3.2-1B (hidden 2048) | Same set, selected layers | Scaling check toward real sizes |
| MiMo-V2.6-Pro | One expert's matrices, tiled | Sanity check on the full-scale target's weight statistics |

**Baselines for every matrix:**
- INT4 round-to-nearest (per-channel, group 128).
- INT4 GPTQ.
- INT3 round-to-nearest.

The optical result is reported as an **equivalent bit-width**: the INT-k whose error it matches.

---

## 7. Noise and error models

Each is a toggle with a severity parameter, applied in Monte Carlo (≥ 32 draws per result).

| Source | Model | Range to sweep |
|---|---|---|
| Etch depth error | Per-pixel phase noise, Gaussian | σ = 0.01–0.2 rad |
| Level miscalibration | Systematic per-level offset | ±0.05–0.3 rad |
| Lateral misalignment | Plate shift (x, y) | 0–1 pixel |
| Rotation | Plate rotation | 0–2 mrad |
| Gap error | d_k ± δ | 0–2% |
| Wavelength drift | λ ± δλ | 0–0.5 nm |
| Pixel edge rounding | Low-pass on phase map | 0–30% of pitch |
| Input encoder | Amplitude/phase error per macro-pixel, finite levels | 4–8 bit |
| Detector | Shot noise (photons per detection), read noise, ADC bits | 100–10,000 photons; 4–8 bit ADC |
| Reference beam | Phase drift between signal and reference | 0–0.2 rad |

**Bench mode adds:**
- SLM 8-bit phase LUT nonlinearity.
- Fringing-field crosstalk between neighboring pixels.
- 60–180 Hz flicker.
- 93% fill factor.
- DMD binary grouping.
- Camera 12-bit ADC with dark noise.

---

## 8. Sweeps

### 8.1 Capacity curve (main result)

Error vs **free phases per weight** = K·P² / (m·n), for K = 1–8 plates, across architectures A–C, on synthetic and real matrices.

Expected shape: error falls steeply then flattens. The knee is the **pixels per weight** number that replaces the "one pixel per weight" assumption in the cost tally.

### 8.2 Precision

- Phase levels L ∈ {4, 8, 16, 32}.
- Detector ADC bits ∈ {4, 6, 8}.
- Photons per detection ∈ {10², 10³, 10⁴}.

### 8.3 Pixel size and model validity

- Pixel pitch from 4λ down to λ/2.
- At λ and below, spot-check 3–5 compiled plates with a rigorous solver: RCWA (`torcwa`, PyTorch) or FDTD (`meep`). Measure the scalar-model error.
- **Output:** the smallest pitch where scalar-compiled plates still meet G1. This sets the real glass density.

### 8.4 Geometry

- Gap distance d (in units of P·pitch²/λ).
- Macro-pixel layout (square, hex, interleaved signs).
- Detector region size.

### 8.5 Tile size

128, 256, 576, 1024, 2048. Error, η, and total pixel count versus tile size.

### 8.6 End to end (G3)

Replace one layer's linears with their compiled optical simulators (including noise) and measure perplexity on a fixed WikiText-2 slice. Then repeat cumulatively: 1, 2, 4, then all 30 layers.

---

## 9. Metrics logged per run

- Relative Frobenius error.
- Activation-weighted error.
- Equivalent bit-width.
- Optical efficiency η.
- Error under noise: median and p95 over Monte Carlo draws.
- Perplexity delta (G3 runs).
- Compile time and GPU memory.
- Full config hash and git commit.

---

## 10. Software layout

```
optical-weights/
  pyproject.toml
  configs/                    # YAML experiment configs; one file = one sweep
    capacity_smollm_q.yaml
    bench_mode.yaml
  owc/                        # optical weight compiler
    propagate.py              # angular spectrum, padding, band-limiting
    system.py                 # encoder → plates → detector, effective matrix
    encode.py                 # macro-pixel layouts, sign encoding, DMD grouping
    detect.py                 # homodyne readout, region integration, ADC
    noise.py                  # every model in section 7
    compile.py                # objectives, QAT phase training, annealing
    archs/                    # A multiplate, B svd, C lowrank, D fourier
    baselines.py              # INT4/INT3 RTN, GPTQ
    export_gds.py             # phase maps → GDSII for nanofab
    rigorous/                 # torcwa / meep spot checks
  models/
    extract.py                # pull matrices + capture activations from HF models
    swap.py                   # replace nn.Linear with optical simulator; perplexity eval
  runs/                       # one dir per run: config, metrics.parquet, phases.npy, plots
  reports/                    # auto-generated summaries
  tests/
    test_propagation.py       # energy conservation, known Fresnel results, reciprocity
    test_linearity.py         # W_opt from probes == W_opt from direct construction
    test_gradients.py         # finite-difference check
```

**Correctness tests come first.** Before any sweep:
- Propagation conserves energy (band-limited).
- It matches analytic Fresnel results for a slit and a lens.
- The effective matrix built from unit-vector probes matches the direct construction.
- Gradients pass finite-difference checks.

---

## 11. Compute plan

- **Field grid:** P×P pixels at 2× oversampling with 2× zero-pad, so a 1024-pixel plate is a 4096² complex64 grid (128 MB per field).
- **Batched forward:** 64 activation vectors per step, about 8 GB, which fits the 24 GB card.
- **Equivalent matrix extraction:** batched unit-vector probes, chunked.
- **ROCm:** confirm `torch.fft` complex64 performance on the 7900 XTX in week 1. If a kernel is slow, fall back to `rocFFT` via CuPy-ROCm.
- **Large tiles:** if 2048-pixel tiles exceed memory, use checkpointed propagation, or run them on rented cloud GPUs. Budget them as the only paid line, a few dollars per sweep.

---

## 12. How Claude runs this

- **Builds:** Claude writes the package, tests, and configs, working through the linked desktop on your machine.
- **Sweep runner:** reads a YAML sweep, queues runs, resumes after crashes, writes one directory per run.
- **Overnight scheduled tasks:** run the next queued sweep. Each morning a summary appears with capacity curves, the best result per matrix, gate status (G1–G4) and the proposed next sweep.
- **Auto-pruning:** configs that are clearly losing (error > 3× baseline after 20% of training) get stopped early.
- **Your part:** approve sweep plans, read the morning summaries, call the gate decisions.

---

## 13. Milestones

| Week | Milestone | Done when |
|---|---|---|
| 1 | Propagation, system model, tests | All tests in section 10 pass; ROCm FFT benchmarked |
| 2 | Compiler (matrix fit), synthetic capacity curve | Error-vs-pixels curve for random 256×256 |
| 3 | Real matrices, activation fit, baselines | SmolLM2 `q_proj` result vs INT4 → **G1 read** |
| 4 | Noise models, Monte Carlo, QAT noise injection | **G2 read** |
| 5 | Architectures B and C, tile sweep | Best architecture chosen |
| 6 | Layer swap and perplexity | **G3 read** |
| 7 | Bench mode, rigorous pixel check | **G4 read**; real glass density number |
| 8 | Report, GDS export of best plates | Stage 2 go/no-go, updated cost tally |

---

## 14. What feeds back into the cost tally

| Tally assumption | Replaced by |
|---|---|
| One pixel per weight | Capacity knee (8.1) |
| λ/2 pixel pitch | Smallest valid pitch (8.3) |
| 4-bit phase etch | Phase levels needed (8.2) |
| Laser power | Efficiency η plus photons-per-detection threshold (8.2) |
| Plate count | K at the knee × tiles |
| Fab tolerance | Noise levels that still pass G2 |

---

## 15. Risks

- **Capacity:** the required pixels per weight comes out ≫ 1, which multiplies glass area. Mitigations are architecture B or C, or accepting larger plates (glass is cheap).
- **Efficiency:** η is low for real weight spectra, which raises the laser and detector budgets. Mitigation: B with Σ normalization, per-tile scaling.
- **Sub-wavelength pixels:** scalar compile fails at λ/2. Density then drops about 4×; re-run the tally.
- **ROCm gaps:** a missing or slow op. Mitigation: CuPy-ROCm, or rent cloud GPUs for the heavy sweeps.
- **The real failure case:** activation-fit error is fine but perplexity still degrades, because errors correlate across layers. G3 catches this; mitigation is noise-aware fine-tuning of the model itself.

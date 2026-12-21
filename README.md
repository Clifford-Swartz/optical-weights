# `optical-weights` (`owc`)

<p align="center">
  <strong>Hardwired Optical Weight Compiler &amp; Wave-Optics Inference Simulator</strong><br/>
  Compiling Pretrained Transformer Projections into Etched Fused-Silica Phase-Plate Stacks — Band-Limited Angular Spectrum · Rigorous 2-D RCWA Maxwell Checks · Construction-Tolerance QAT · Sunlight Étendue &amp; Homodyne Shot-Noise Radiometry · GDSII Lithography Export · Bare-Metal RDNA3 (<code>gfx1100</code>) HIP C++ Accelerators
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B%20%7C%20PyTorch%202.x-3b82f6?style=flat-square" alt="Python / PyTorch"/>
  <img src="https://img.shields.io/badge/Wave%20Optics-Angular%20Spectrum%20%2B%202D%20RCWA-10b981?style=flat-square" alt="Wave Optics"/>
  <img src="https://img.shields.io/badge/HIP%20Kernels-RDNA3%20gfx1100%20%2B%20CUDA%2FCPU%20Fallback-f97316?style=flat-square" alt="GPU Acceleration"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-8b5cf6?style=flat-square" alt="MITNC-1.0 License"/></a>
</p>

![Light Through the Plates — Interactive Wave-Optics Bench](docs/hero_plates.png)

---

## 1. What Question Does This Repository Answer?

Can a stack of **passive etched dielectric phase plates** ($\lambda = 940\text{ nm}$), illuminated by a coherent signed input field and read out by homodyne reference-beam detectors, execute **pretrained** LLM linear projections ($y = W x$) at **`<= INT4` quantization error** — and **stay there** under realistic nanofabrication etch errors, sub-pixel plate misalignment, edge rounding, inter-tile wave crosstalk, and photon shot / ADC noise?

Every study in `optical-weights` (`owc`) is designed to measure the physical limits honestly rather than hide them:
- **Exact scalar diffraction + rigorous vector Maxwell cross-checks:** Band-limited angular-spectrum propagation ([Matsushima & Shimobaba 2009](owc/propagate.py)) with fine-grid transfer verification (`oversample` $4 \to 8 \to 16$), cross-checked against 2-D vector **Rigorous Coupled-Wave Analysis (RCWA)** in [`owc/rigorous/`](owc/rigorous/).
- **Passivity & photon budget tracked explicitly:** A passive plate stack has singular values $\sigma_{\max}(T) \le 1$, forcing singular-value spread in $W$ into rejected modes (low optical efficiency $\eta$). Every run logs $\eta$, $\eta_{\text{signal}}$, and $\eta_{\text{plane}}$, setting the real laser / photon energy floor.
- **Full SHA-256 provenance & zero unmeasured hardware claims:** All results in this repository are software wave-optics simulations (`hardware_measurements = 0` is recorded explicitly in every study manifest alongside input/script SHA-256 digests). Hardware switching speed, modulator wall-plug efficiency, and thick-wafer packaging remain Stage 2/3 bench measurements.

* **Stage 1 Engineering Plan:** [`stage1-simulation-plan.md`](stage1-simulation-plan.md)
* **Binding Physical Conventions & Module Contract:** [`DESIGN.md`](DESIGN.md)

---

## 2. Quickstart (30 Seconds on CPU — No Model Download Required)

### A. Run Frozen `Candidate C1` (`64×64` Compiled Etched-Glass Block)
[`artifacts/candidate-c1/`](artifacts/candidate-c1/) ships a self-contained, frozen 4-plate $64 \times 64$ fused-silica tile (`L = 16` quantized phase levels, `pitch = 16λ = 15.04 µm`, factory-calibrated single-scalar gain, 8-bit encoder/ADC + 1,000-photon homodyne shot/jitter readout) compiled from `SmolLM2-135M` Layer 15 `q_proj`:

```bash
python artifacts/candidate-c1/run.py
```

Or run your own `(..., 64)` vectors through the noisy assembled optical transfer:
```bash
python artifacts/candidate-c1/run.py --input artifacts/candidate-c1/example_input.npy --output /tmp/preds.npy --seed 42
```

### B. Interactive Wave-Optics Visualizers (Zero Build Step)
Open either standalone HTML bench directly in a browser:
- **[`viz/light-through-the-plates.html`](viz/light-through-the-plates.html)** — Live in-browser 2-D FFT angular-spectrum simulator propagating $940\text{ nm}$ light through 3 compiled `SmolLM2` etched phase plates onto 16 homodyne detectors, with real-time sliders for etch-depth noise, lateral misalignment, wavelength drift, and photon shot noise.
- **[`viz/optical-box-budget.html`](viz/optical-box-budget.html)** — Physical module geometry, gap scaling, and photon/power budget explorer.

### C. Run the Physics & Compiler Test Suite
```bash
pip install -e .
pytest -q -m "not slow"
```

---

## 3. Physical Model

```text
input encoder ──d0──► plate 1 ──d1──► plate 2 ── … ──► plate K ──dK──► detector plane
(signed/pair field)   diag(e^{iφ₁})   diag(e^{iφ₂})    diag(e^{iφ_K})  (+ homodyne ref r_k)
```

For input vector $x \in \mathbb{R}^N$ encoded onto non-overlapping unit-energy macro-pixels $u_0 = E(x)$ (either coherent signed amplitude or glass-mode $\pi$-step dual-rail $z = [\text{ReLU}(x), \text{ReLU}(-x)]$), propagation through $K$ quantized phase plates ($L$ discrete etch levels $\Delta\phi = 2\pi / L$) obeys:

$$u_k = \operatorname{diag}\!\left(e^{i \phi_{k,\text{fab}}}\right) \mathcal{H}(d_{k-1})\, u_{k-1}, \qquad u_{\text{out}} = \mathcal{H}(d_K)\, u_K$$

$$\mathcal{H}(d)\, u = \mathcal{F}^{-1}\!\left\{\mathcal{F}\{u\} \cdot \exp\!\left(i 2\pi d \left[\sqrt{\lambda^{-2} - f_x^2 - f_y^2} - \lambda^{-1}\right]\right)\right\}, \qquad y_k = \operatorname{Re}\!\left(\sum_{p \in \Omega_k} u_{\text{out}}[p]\, r_k^*[p]\right)$$

Because $\mathcal{H}$ and $\operatorname{diag}(e^{i\phi_k})$ are linear in the complex field, the stack implements an exact passive linear operator $y = s \, W_{\text{opt}} x$ ($\|C_{\text{opt}}\|_2 \le 1$, scalar detector gain $s$). Phase masks are compiled against real captured Transformer activations (`L = E_x \|s W_opt x - W x\|^2 / E_x \|W x\|^2`) using straight-through quantization annealing, fabrication-noise injection (`DeviceDraw`), and fine-grid oversample refinement.

---

## 4. Key Empirical Findings

### 4.1 Monolithic Untiled Plates Pass Noise-Free (`G1`), Fail Under Joint Fab Tolerances (`G2`)
On `SmolLM2-135M` Layer 15 (`576×576` & `1536×576` projections, $K = 4$ plates, $L = 16$ etch levels, $\le 4\text{–}5.3$ phase pixels per weight; [`reports/2026-11-06_summary.md`](reports/2026-11-06_summary.md)):
- **Noise-free (`G1` / noise-free `G3` — PASS):** `q_proj` achieves relative activation error **`0.0490`** vs `INT4-RTN (g128)` **`0.0891`** (`0.551× INT4`, **4.83 equivalent bits**). Replacing **all 7 linear projections** of Layer 15 simultaneously with noise-free compiled optics shifts WikiText-2 perplexity by **`+0.0371`** (17.4632 → 17.5003) vs **`+0.1068`** for `INT4-RTN` ([`reports/g3_smollm2_L15.json`](reports/g3_smollm2_L15.json)).
- **Joint realistic fabrication + receiver corner (`G2` — FAIL on untiled `576×576`):** Applying simultaneous etch error ($\sigma = 0.05\text{ rad}$), level offset ($0.05\text{ rad}$), lateral shift ($0.25\text{ px}$), rotation ($0.5\text{ mrad}$), gap tolerance ($0.5\%$), $10\%$ pixel edge rounding, 8-bit encoder/ADC, $10^3$ photons, and $0.02\text{ rad}$ reference jitter degrades untiled `576×576` median error to **`8.54× INT4`** ($\Delta\text{PPL} = +3.64$). Sensitivity sweeps isolate the three dominant killers on large monolithic plates: **pixel edge rounding**, **axial gap tolerance (`gap_rel`)**, and **sub-pixel lateral shift (`shift_px`)**.

![Single-Source Fabrication & Readout Noise Tolerance Curves](reports/2026-11-06_noise.png)

### 4.2 Rigorous Vector Maxwell (2-D RCWA) Pixel-Pitch Crossover (`§8.3`)
Spot-checking scalar Thin-Element Approximation (`TEA`) plates against full vector **2-D RCWA** ([`reports/rigorous_pitch.md`](reports/rigorous_pitch.md), [`rigorous_pitch_tio2.md`](reports/rigorous_pitch_tio2.md), [`rigorous_pitch_silicon.md`](reports/rigorous_pitch_silicon.md)):
- Sub-wavelength and near-wavelength pitches (`0.5λ`, `1λ`, `2λ`, `4λ`) **fail `G1` across fused silica ($n = 1.4507$), $\text{TiO}_2$ ($n = 2.4$), and silicon ($n = 3.6$)** when compiled under scalar `TEA` due to inter-step waveguide coupling, reflection, and polarization cross-coupling inside the $2.08\lambda$ relief depth.
- In fused silica, the scalar-to-rigorous `G1` crossover occurs at **`8λ` (`7.52 µm` at `940 nm`, marginal)** and is cleanly satisfied at **`16λ` (`15.04 µm`)**, which sets the baseline feature pitch for all construction-aware tiled modules below.

### 4.3 Construction-Aware Tiled Glass Progression (`C1 → L1 → M1 → R1 → P2`)
Breaking projections into **$64 \times 64$ tiles** (`K = 4, P = 64, L = 16, pitch = 16λ = 15.04 µm`, compiled directly with Gauss-Legendre subpixel edge-rounding and construction-noise QAT + frozen 1-scalar-per-tile factory calibration) resolves the `G2`/`G3` failure completely ([`reports/system_levers/`](reports/system_levers/)):

| Study | Scope | Weights / Tiles | Key Result vs `INT4-RTN (g128)` (`R = err / err_INT4`) | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **`C1`** ([`candidate_c1_audit.json`](reports/system_levers/candidate_c1_audit.json)) | Frozen `64×64` `q_proj` tile, 3 seeds × 32 physical assemblies, 4,096 fresh tokens | `4,096` (`1` tile) | `100%` of assemblies beat `INT4` (`median R = 0.881`, `p95 R = 0.906`); tile $\Delta\text{PPL} = -5.1\times 10^{-6}$ | **PASS** |
| **Full Projection** ([`projection_full_audit.json`](reports/system_levers/projection_full_audit.json)) | Full `576×576` `q_proj`: Monolithic `576` vs Tiled `81 × (64×64)` + noisy I/O | `331,776` (`81` tiles) | Monolithic fails (`R = 1.029`); **Tiled `64` passes (`R = 0.582`, $\Delta\text{PPL} = +0.0017$ vs `INT4` $+0.0079$)**; pre-ADC analog sum cuts ADCs $9\times$ | **PASS (Tiled)** |
| **`L1` Decoder Layer** ([`layer_audit_os8.json`](reports/system_levers/layer_audit_os8.json)) | All **7 projections** of Layer 15 (`q/k/v/o/gate/up/down`) at `oversample=8` + noisy 8-bit/10-bit I/O | `3,538,944` (`864` tiles) | All 7 projections pass (`R = 0.584–0.986`); full noisy layer **$\Delta\text{PPL} = +0.0495$ (8b ADC) / $+0.0363$ (10b ADC)** vs `INT4` **`+0.1068`** | **PASS** |
| **`M1` Shared Sheet** ([`module_m1_summary.json`](reports/system_levers/module_m1_summary.json)) | $2\times 2$ and $4\times 4$ tiles etched on **shared rigid glass sheets** + joint-wave inter-tile crosstalk | `16` tiles / module | All 8 sampled rigid assemblies pass (`4×4` `full median R = 0.524`, `core p95 R = 0.897`); crosstalk $<0.51\%$ | **PASS** |
| **`R1` Source Routing** ([`source_routing_r1_joint_summary.json`](reports/system_levers/source_routing_r1_joint_summary.json)) | Shared-source fan-out, quantized field/phase encoding, loss & drift across 208 assessments | `8` assemblies × `26` cases | Zero classification flips between `oversample=8` and `oversample=12` (`max ΔR = 0.031`) | **PASS** |
| **`P2` Packed Layer** ([`packed_p2/summary.json`](reports/system_levers/packed_p2/summary.json)) | **Complete 864-tile Layer 15 packed onto 54 shared $4\times 4$ glass modules**, 1 source & 1 receiver bank | `3,538,944` (`54` modules) | **All 7 projections pass under joint wave crosstalk + timed receiver noise** (`worst R = 0.956` on `down_proj`; **$\Delta\text{PPL} = +0.067$ vs `INT4` $+0.1068$**) | **JOINT PASS** |
| **`S3` & `B1` Budget** ([`machine_budget_b1.json`](reports/system_levers/machine_budget_b1.json)) | 3-layer stack (`2,592` tiles / `10.6M` weights, `162` shared $4\times 4$ modules) & 30-layer physical box geometry | `10,616,832` (`162` modules) | At `scale=1` (`15.04 µm` pitch), each $4\times 4$ module is **$6.74\text{ mm}$ wide** with **$77.0\text{ mm}$** 5-gap flight path (`1.78 µJ/layer` optical signal carrier floor) | **COMPLETE** |

### 4.4 Sunlight Étendue & Single-Mode Homodyne Radiometry
Can passive sunlight replace the coherent laser source? [`owc/solar_noise.py`](owc/solar_noise.py) and [`owc/source_covariance.py`](owc/source_covariance.py) evaluate analytical angular mutual coherence and ASTM G173-03 direct-normal solar radiometry ([`reports/source_acceptance/CONFIRMATION.md`](reports/source_acceptance/CONFIRMATION.md), [`reports/sunlight_noise/README.md`](reports/sunlight_noise/README.md)):
- **Mean accuracy survives broad light, photon rate per reference mode does not:** Projecting the reference arm onto a single uniform spatial mode preserves ensemble-mean matrix accuracy across the full $4.65\text{ mrad}$ solar disk + $2\text{ nm}$ spectral band (`6.83%` error vs `9.01%` `INT4` target), **but** radiance conservation (étendue $A\Omega \ge \lambda^2$) caps the solar power coupled into that single spatial reference mode at **~$2.6\text{ nW}$** regardless of collector diameter.
- With the passive uniform-beam input mask, matching `INT4-RTN` SNR requires **~92–113 s** of solar integration per $576\times 576$ MVM (or **~69 ms** under an idealized lossless single-mode beam shaper), versus **`152 µs` (`114 ns` lossless)** with a **`1 mW` narrowband laser**.

<p align="center">
  <img src="reports/sunlight_noise/photon_budget.png" width="49%" alt="Solar vs Laser Homodyne Photon Budget"/>
  <img src="reports/source_acceptance/confirmed_acceptance.png" width="49%" alt="Spectral and Solar-Disk Angular Acceptance"/>
</p>

---

## 5. Bare-Metal AMD RDNA3 (`gfx1100`) HIP C++ Accelerators

All modules run out-of-the-box on **any PyTorch CPU, CUDA, or ROCm device**. On AMD Radeon RX 7900 XTX (`gfx1100`), two optional zero-dependency HIP C++ extensions eliminate memory-bandwidth and `complex128` eigensolver bottlenecks while remaining bitwise-faithful to the frozen reference physics:

1. **Wave-Optics & Poisson-Folded Propagation Kernel ([`owc/csrc/fast_optics_gfx1100.cu`](owc/csrc/fast_optics_gfx1100.cu) / [`owc/fast_optics.py`](owc/fast_optics.py)):**
   - `FastNarrowEdges`: Register-resident 1-D edge + 2-D corner Gauss-Legendre subpixel quadrature with a zero-atomic deterministic $3\times 3$ adjoint gather (eliminating 33.5M/step 6-D complex intermediate tensors during construction-aware QAT).
   - `FastStreamedModule`: Exploits gap-0 translation invariance (`1` canonical FFT pair instead of `1,024`) and **Poisson-summation lattice-folded `IFFT2`** at gap $K$ (`112×112` instead of `7168×7168` on $4\times 4$ `SharedPlateModule` — a **`4,096×` smaller inverse FFT**) with zero synchronous PCIe host stalls.
   - Build on ROCm (`gfx1100`): `bash owc/csrc/build_fast_optics_gfx1100.sh`
2. **15-Prime Ozaki-II INT8-WMMA `FP64` & `complex128` RCWA Solver ([`owc/rigorous/csrc/ozaki2_gfx1100.cu`](owc/rigorous/csrc/ozaki2_gfx1100.cu) / [`owc/rigorous/ozaki_gfx1100.py`](owc/rigorous/ozaki_gfx1100.py)):**
   - Consumer GPUs have nerfed native FP64 throughput, starving rigorous 2-D RCWA Fourier-mode `complex128` `ZGEMM` and matrix-inversion (`ZINV`) steps.
   - Decomposes `FP64`/`complex128` matrices into **15 coprime modular INT8 slices**, executes Wave32 RDNA3 **INT8 WMMA** tensor instructions, and reconstructs exact double-precision products via 128-bit Chinese Remainder Theorem (`CRT`) arithmetic directly on the active PyTorch HIP stream.
   - Build on ROCm (`gfx1100`): `bash owc/rigorous/csrc/build_ozaki2_gfx1100.sh`

---

## 6. Repository Layout & Sweep Workflows

```text
optical-weights/
├── artifacts/candidate-c1/   # Self-contained 64x64 compiled 4-plate artifact + zero-download CPU runner
├── configs/                  # Reproducible YAML sweeps (G1-G4) & JSON study specs (C1, L1, M1, R1, P2, S3)
├── models/                   # HuggingFace matrix/activation extraction, OpticalLinear layer swap & WikiText-2 PPL
├── owc/                      # Core Optical Weight Compiler package
│   ├── propagate.py          # Band-limited angular spectrum, transfer cache & unitary adjoint
│   ├── encode.py detect.py   # Coherent signed & pi-step dual-rail macro-pixel encoders; homodyne readout
│   ├── system.py compile.py  # PlateStack, DeviceDraw fab/alignment model, STE QAT & oversample refinement
│   ├── archs/                # A: Multi-plate diffractive, B: SVD split, C: Low-rank+digital, D: 4f Fourier
│   ├── shared_module.py      # Shared 2x2 / 4x4 glass sheet packing, rigid transforms & joint-wave crosstalk
│   ├── packed_layer.py       # Full 864-tile P2 packed decoder layer & 3-layer S3 stack orchestration
│   ├── solar_noise.py        # ASTM G173-03 radiometry, étendue & mode-selective homodyne shot/thermal noise
│   ├── export_gds.py         # log2(L) binary-weighted lithography etch masks (GDSII via gdstk + 16-bit PNG)
│   ├── csrc/                 # Bare-metal gfx1100 HIP C++ subpixel edge & fast-optics kernel
│   └── rigorous/             # 2-D RCWA + multislice Maxwell checks & 15-prime Ozaki-II INT8-WMMA FP64/ZINV
├── reports/                  # Study summaries, RCWA pitch tables, sunlight noise proofs & G3 perplexity JSONs
├── scripts/                  # Study drivers, audit/verification scripts & ROCm FFT benchmarks
├── tests/                    # 90+ physics unit tests (unitarity, reciprocity, linearity, RCWA, GDS roundtrip)
└── viz/                      # Standalone interactive HTML wave-propagation & geometry visualizers
```

### Running Parameter Sweeps & Lithography Mask Export
```bash
# Quick end-to-end smoke check (architectures A/B/C/D, tiling, Monte Carlo noise, GDSII export)
python -m owc.runner configs/smoke.yaml

# Dry-run cost & VRAM estimator for a full sweep
python -m owc.runner configs/capacity_smollm_q.yaml --dry-run

# Verify finished phase plates on finer oversample grids (4x and 8x)
python -m owc.transfer runs/<sweep>/<run_hash> --oversample 4 8

# Regenerate Markdown + CSV + PNG summary tables across completed runs
python -m owc.report
```

`owc.export_gds.export_plate_gds` exports each $L$-level quantized plate into $\log_2 L$ binary-weighted lithography etch masks (`1 nm` precision GDSII with corner alignment crosses and JSON depth/material sidecar) ready for fused-silica reactive-ion etching.

---

## License

Released under the **[MIT + NO CLAUDE License (`MITNC-1.0`)](./LICENSE)** — Copyright (c) 2026 Clifford Swartz.

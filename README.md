# optical-weights

Stage 1 of the hardwired optical-inference project: a PyTorch simulation that compiles **pretrained LLM
weight matrices into stacks of passive etched phase plates**, driven by a coherent input array and read by
homodyne detectors. It answers one question: *can such optics reproduce a pretrained weight matrix as
accurately as INT4 quantisation, robustly under fabrication and detector noise?* It also produces the numbers
the full-scale cost tally needs: pixels per weight, plates per matrix, phase levels, optical efficiency and fab
tolerance.

* Plan: `../stage1-simulation-plan.md` (section numbers like §8.1 refer to it).
* Binding conventions and module APIs: [`DESIGN.md`](DESIGN.md).

## Gates to Stage 2

| Gate | Criterion | Where it is measured |
|---|---|---|
| G1 | SmolLM2-135M `q_proj` (576x576): compiled error <= INT4-RTN (g128) error | any run on that matrix with quantised phases (`configs/capacity_smollm_q.yaml`) |
| G2 | same under Monte Carlo fab + detector noise: median <= 1.5x INT4 | `configs/noise_g2.yaml` (the `G2-corner` run) |
| G3 | one full layer optical: perplexity increase <= INT4-RTN increase | `models.swap`, results in `reports/g3_*.json` |
| G4 | bench emulation (SLM + DMD + camera) within 2x of glass | `configs/bench_mode.yaml` |

The runner flags every run (`metrics.json -> gates`), and the morning report turns the flags into a
pass / fail / not-run table with evidence.

## Layout

```
owc/                  optical weight compiler
  config.py           RunConfig dataclasses (matrix, optics, compile, noise, bench), overrides, config hash
  metrics.py utils.py shared errors / equivalent bits / Monte Carlo summaries; device, seeding, provenance
  propagate.py encode.py detect.py system.py      band-limited angular spectrum, encoder, homodyne detector,
                                                  plate stack and effective matrix (architecture A)
  compile.py tiling.py archs/                     QAT phase training, tiling, architectures B/C/D
  baselines.py matrices.py noise.py bench.py      INT-k RTN/GPTQ, matrix loading, §7 noise models, bench mode
  rigorous/           RCWA spot checks of the scalar model (§8.3)
  transfer.py         rebuild a compiled device from its state on any field grid; transfer check
  g3.py               G3: a decoder layer's linears as optics (from run dirs), perplexity vs INT4-RTN
  runner.py           YAML sweep -> one directory per run (resume, caches, plots, gates)
  queue.py            overnight queue of sweeps (configs/queue/)
  report.py           morning summary (reports/<date>_summary.md)
  export_gds.py       phase maps -> binary-weighted multi-level GDSII masks + 16-bit PNGs
models/               HF matrix/activation extraction, layer swap + perplexity (G3)
configs/*.yaml        one file = one sweep (see below); configs/queue/ = pending sweeps
runs/<sweep>/<hash>/  one directory per run (gitignored)
reports/              summaries, benchmark notes, G3 results
data/                 caches: baselines, activations, tokens (gitignored)
scripts/wsl, wsl.ps1  run a command in WSL with the venv; overnight.sh / overnight.ps1 nightly driver
tests/                pytest suite
```

## Running things

All Python runs inside WSL (Ubuntu-24.04, venv `/root/venvs/owc`, torch 2.9.1 + ROCm 6.4; the RX 7900 XTX is
`cuda`). Windows Python has no ROCm torch. From Git Bash at the repo root:

```bash
scripts/wsl python -m pytest -q                       # all tests (append: 2>&1 | tr -d '\r')
scripts/wsl python -m pytest -q -m "not slow"         # skip the long ones
scripts/wsl python -m pytest -q tests/test_runner.py tests/test_gds.py
```

From PowerShell: `.\scripts\wsl.ps1 python -m pytest -q`. The GPU may be shared: keep ad-hoc jobs small.

### Sweeps

```bash
scripts/wsl python -m owc.runner configs/smoke.yaml             # end-to-end check, < 5 min
scripts/wsl python -m owc.runner configs/capacity_synth.yaml --dry-run   # list runs, status, time estimate
scripts/wsl python -m owc.runner configs/a.yaml configs/b.yaml --max-runs 3
scripts/wsl python -m owc.runner configs/precision.yaml --only 6ca293 --force   # recompute one config
```

A sweep file is a base `RunConfig` plus overrides:

```yaml
name: capacity_synth            # -> runs/capacity_synth/<config hash>/
order: listed                   # or "cost": cheapest estimated runs first
base:  {matrix: {source: synthetic, m: 256, n: 256}, optics: {levels: 16}, compile: {steps: 1000}}
sweep: {matrix.kind: [gaussian, orthogonal]}          # cartesian product
zip:   {optics.P: [192, 768], compile.batch: [32, 16]} # zipped (equal lengths), crossed with sweep
runs:  [{optics.K: 2}, {name: wide, optics.K: 8}]      # explicit list, crossed with sweep x zip
```

Runs = `sweep x zip x runs`. Overrides may be dotted keys or nested dicts (nested dicts merge into the base
section). YAML `940e-9` is read as a float; values are type-checked against the dataclasses, so typos fail at
expansion (`--dry-run`), not mid-run. The run directory name is `owc.config.config_hash` of the resolved config
(name/notes excluded); identical configs in two sweeps are computed once and copied.

Each run directory (DESIGN §5): `config.yaml`, `provenance.json` (source hash, git commit, torch, device),
`metrics.json` (errors in both metrics, equivalent bits, eta/eta_signal/eta_plane, free phases per weight,
baselines, transfer check, Monte Carlo and bench summaries, gate flags), `history.parquet`, `mc.parquet`,
`phases.npy` (continuous), `levels.npy` (quantised), `C_opt.npy` (complex effective matrix for `owc.g3`;
`C_tiles.npz` with per-tile matrices and gains for tiled runs), `system.pt` (the compiled system's state, from
which `owc.transfer.load_run` rebuilds the device), `scale.json`, `layout.json`, `plots/*.png`, `plates/*.png`
(16-bit phase maps), `gds/` (if `export_gds`), `log.txt`, and `DONE`. Lifecycle:

* `DONE` runs are skipped; `--force` recomputes.
* `ckpt.pt` (written by the compiler) is resumed; `compiled.pt` (written by the runner after compiling) lets a
  run that failed or was killed later (Monte Carlo, bench, GDS) skip the compile.
* `ERROR` holds the traceback; the run is retried on the next invocation (`ERROR.prev` keeps the old one).
* `LOCK` stops two processes from running the same config; a lock of a dead process is taken over.
* Runs differing only in evaluation settings (noise without `compile.noise_train`, `mc_draws`, `bench`,
  `export_gds`) share one compile through `runs/_cache/compiled/`; compiles longer than 10 min are kept there
  for later sweeps (`--keep-compile-min`). Any source change invalidates the cache; deleting it is always safe.
* Baseline tables (INT2-8 RTN, GPTQ) are cached per matrix in `data/baselines/`.

### Field grid: refinement and transfer check

At `optics.oversample: 2` a plate pixel is 2 x 2 field samples, so the grid's Nyquist frequency equals
`1/pitch` and the light that sharp pixel edges diffract beyond it is aliased back into the band. Plates trained
there lose about 2x in accuracy on a converged grid (a 32 x 32 Gaussian at P = 64, K = 4: 0.0365 at oversample 2,
0.0748 at oversample 8), which is the size of the INT4 error itself. Two mechanisms keep the numbers honest:

* `compile.refine_oversample: 4`, `compile.refine_steps: N` (and `refine_batch`): after the main compile, N
  quantised steps on the oversample-4 grid (owc/compile.py "Grid refinement"; 10 % of the steps recovers the
  converged accuracy, at ~3x less cost than training at oversample 4). The G1-relevant configs use it.
* `check_oversample` (RunConfig; default auto = 4 when the final grid is coarser): the runner re-evaluates the
  finished plates on a finer grid (`owc.transfer`), records `matrix_err_fine` / `act_err_fine`, and the G1
  flag then requires both grids to meet INT4. `python -m owc.transfer RUN_DIR --oversample 4 8` repeats it.
  Refined (oversample-4) plates are within ~5 % of a converged grid; confirm a marginal G1 pass with
  `--oversample 8` (~2-3 min at P = 576).

Architecture D is exempt: its lenses are DFTs of the grid (focal length `n dx^2 / lambda`), so another
oversample is another device. Pipeline-check sweeps (a name containing `smoke`) never count as gate evidence.

### Configs

| File | What (plan §) | Runs | Estimate |
|---|---|---|---|
| `smoke.yaml` | archs A/B/C/D, tiling, 4-draw noise MC, GDS export on a 32x32 matrix | 5 | < 1 min |
| `capacity_synth.yaml` | §8.1 week 2: 256x256 gaussian/orthogonal/lowrank/heavytail, K 1-8, fppw 0.25-16 | 100 | ~2.7 h |
| `capacity_smollm_q.yaml` | §8.1 week 3 (G1): q_proj L15, activation vs matrix objective, K 2/4/8, P 192-768 | 30 | ~7.4 h |
| `precision.yaml` | §8.2: phase levels 4-32; ADC bits x photons | 13 | ~1.4 h |
| `pitch.yaml` | §8.3 scalar part: pitch 4, 2, 1, 1/2 lambda | 4 | ~1.3 h |
| `geometry.yaml` | §8.4: gaps, hex lattices, pair sign encoding, fills (q_proj 256 block) | 16 | ~0.5 h |
| `tiles.yaml` | §8.5: tiles 128-2048 at matched budget, Llama-3.2-1B q_proj + synthetic | 10 | ~4.9 h |
| `noise_g2.yaml` | §7 / G2: one-at-a-time severity sweeps for every source + realistic corner, 32 draws | 58 | ~14 h |
| `archs.yaml` | §4: A/B/C/D at matched pixel budgets | 10 | ~2 h |
| `bench_mode.yaml` | G4: SLM 8 um + DMD + camera emulation | 5 | ~15 min |
| `g3_layer.yaml` | G3: all 7 linears of SmolLM2 layer 15 at the G1 design point (gate/up/down tiled) | 7 | ~3.7 h |
| `g3_smoke.yaml` | G3 plumbing check: the same 7 linears with tiny optics (not gate evidence) | 7 | ~1 min |

Estimates come from a cost model built on measured step times (owc/runner.py `_PROP_MEASURED`: seconds per
propagation of one field, n = 256-9216, RX 7900 XTX; a training step of arch A costs `2 (K+1) B` of them) plus
the measured evaluation, Monte Carlo and bench costs; `--dry-run` prints them per run together with the
estimated peak GPU memory (`estimate_memory_gb`, measured `(B (2 + K/4) + 6) n^2 8` bytes). The G1 design point
(q_proj, A, K=4, P=576, L=16, activation objective, 2000 steps + 200 oversample-4 refinement steps) is shared by
the capacity, archs, pitch, precision, noise and G3 sweeps, so it is compiled once. Gradient checkpointing is
off everywhere: in owc each plate already keeps only its plate-sized crop, so it saves no memory and costs 39 %.

### Reports

```bash
scripts/wsl python -m owc.report                 # -> reports/<YYYY-MM-DD>_summary.md, .csv, *.png
```

### G3 (one layer optical)

```bash
scripts/wsl python -m owc.runner configs/g3_layer.yaml                  # compile the 7 linears of layer 15
scripts/wsl python -m owc.g3 --layer 15 --sweep g3_layer                # noise-free -> reports/g3_smollm2_L15.json
scripts/wsl python -m owc.g3 --layer 15 --sweep g3_layer --noise g2_corner --draws 4 --per-projection
```

`owc.g3` picks the best finished run per projection (lowest converged-grid error), builds
`models.swap.OpticalLinear` layers from the per-tile complex effective matrices, gains and encodings (arch C's
digital residual stays digital), optionally adds noise (static device draws on the rebuilt systems, input DAC,
homodyne shot/read noise and ADC per tile, per-tile gain recalibration on cached training activations), and
measures WikiText-2 perplexity against the INT4-RTN delta of `reports/g3_baselines.json`. `--smoke` writes to
`runs/_g3/` instead (never gate evidence).

The summary covers run status per sweep, the gate table, the best result per matrix, capacity curves
(error vs free phases per weight `K P^2/(m n)` with INT4-RTN / INT3-RTN / GPTQ-INT4 reference lines) and the
capacity knee, architectures, precision, pitch, geometry, tile size, noise tolerances, bench mode, efficiency,
the §14 cost-tally feedback table (capacity knee, smallest valid pitch, phase levels needed, eta + photon
threshold -> optical energy per MVM, plate count, fab tolerances passing G2), errors, and a rule-based
**proposed next sweep** with a YAML snippet to review. Every chart has a table twin in the Markdown and the
CSV.

### Overnight queue

```bash
scripts/wsl python -m owc.queue add configs/smoke.yaml configs/capacity_synth.yaml   # validate + enqueue
scripts/wsl python -m owc.queue status
scripts/wsl python -m owc.queue run --max-hours 8          # then writes the report
scripts/overnight.sh 8                                    # same, logging to runs/overnight_<time>.log
```

Sweeps wait in `configs/queue/` and run in file-name order (`add` prefixes a timestamp; name a file
`00_*.yaml` to jump the queue). Each sweep runs in its own runner process. A sweep whose runs are all DONE or
ERROR moves to `configs/queue/done/`; unparseable files move to `configs/queue/failed/`. No new run starts after
`--max-hours`; killing the queue is safe, and the next `run` resumes where it stopped.

To run it every night, register a Windows Task Scheduler job that calls `scripts/overnight.ps1`. Its header
holds the exact `Register-ScheduledTask` commands. Nothing is registered automatically. The job must run
under your own account so it can see the WSL distribution.

## GDS export (Stage 3 handoff)

`owc.export_gds.export_plate_gds(levels, L, pitch, path, wavelength, n_material=1.4507)` writes one plate as
`log2 L` binary-weighted etch masks (1 um units, 1 nm precision): GDS layer `j+1` holds the pixels etched by
`2^j lambda / ((n-1) L)` in step `j`. The level map is encoded through the etch index `e = L-1-l`, so the
remaining relief is `l lambda/((n-1)L)` and the transmitted phase is `2 pi l / L` plus one global constant under
the `exp(-i w t)` convention of DESIGN §1. Etching depth proportional to `l` would make the conjugate plate.
Pixel runs are merged into rectangles. The top cell carries corner alignment crosses on every layer and a
label, and a JSON sidecar records depths, material, wavelength, pitch, polygon counts and the orientation
convention. `read_plate_gds` reads a file back to the level map. `export_phase_png` writes 16-bit grayscale
(`level * 65535 // (L-1)`).

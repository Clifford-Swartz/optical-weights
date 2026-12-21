# Source acceptance screening

See [CONFIRMATION.md](CONFIRMATION.md) for refined wavelength sampling, physical reference filtering, and joint wavelength/angular tests. The angular curves below are screening models, not universal limits.

Run: `runs/capacity_smollm_q/24e9d8efd1`. Full saved 576 x 576 device, oversample 4.
64 calibration vectors and 64 held-out validation vectors. No plate retraining.
INT4-RTN error on the same validation vectors: 0.090132.
Zero-offset field propagation agrees with saved complex matrix to relative 1.79e-07.

## Interpretation

Each independent source wavelength/direction is propagated separately. Its own signal/reference interference is formed before averaging detector responses.
Fixed reference is on-axis. Co-tilted reference is an ideal matched angular reference; its implementability and radiometric throughput are not established.
Global gain is recalibrated once for each source distribution on calibration vectors, then tested on separate validation vectors.
These are deterministic error floors. Passing leaves limited room for photon/detector/fabrication noise.

## Spectral acceptance (on-axis, centered at 940 nm)

| Full band | Matched paths error | 100 um residual OPD error | Below INT4, matched |
|---|---:|---:|---|
| 0.2 nm | 0.049114 | 0.049163 | True |
| 0.5 nm | 0.049328 | 0.049707 | True |
| 1 nm | 0.050753 | 0.054023 | True |
| 2 nm | 0.064071 | 0.094713 | True |
| 4 nm | 0.148686 | 0.357433 | False |
| 6 nm | 0.296505 | 0.617570 | False |
| 10 nm | 0.622830 | 0.382801 | False |
| 20 nm | 0.999285 | 0.862280 | False |
| 40 nm | 0.997113 | 0.965846 | False |
| 100 nm | 0.999048 | 0.993049 | False |

## Angular acceptance (940 nm, uniform source disk)

| Cone half-angle | Fixed reference error | Co-tilted reference error | Below INT4, co-tilted |
|---|---:|---:|---|
| 0.003 mrad | 0.049072 | 0.049073 | True |
| 0.01 mrad | 0.049075 | 0.049087 | True |
| 0.03 mrad | 0.049117 | 0.049403 | True |
| 0.1 mrad | 0.051351 | 0.071005 | True |
| 0.3 mrad | 0.131832 | 0.360008 | False |
| 1 mrad | 0.296149 | 0.865157 | False |
| 3 mrad | 0.952339 | 0.993332 | False |
| 4.65 mrad | 0.901779 | 0.999531 | False |

![Acceptance curves](acceptance.png)

## Limits and next checks

- Frozen scalar thin-plate model, nondispersive relief.
- No fabrication, detector, photon, solar tracking or weather noise.
- Flat spectral power and uniform centered angular disks.
- Power-weighted homodyne cross responses, not coherent sums of independent source fields.
- Matched on-axis carrier paths; co-tilted reference geometry is ideal and must be constructed.
- Global gain fitted on calibration half, evaluated on separate held-out half.
- Spectral and angular integrals use sampled trapezoid quadrature; convergence must be checked near the boundary.
- Spectral and angular tolerances measured separately; their Cartesian product is NOT validated.
- Only existing 940 nm design assessed; broadband retraining could change tolerances.

Point responses and integration nodes/weights are saved in sweep.json; point data also in sweep_points.csv.
Cached complex detector cross responses are in runs/_source_acceptance/7af953c775037a65.
A detected spectral or angular boundary is a sampled bracket, not a certified tolerance.
Use more input vectors and denser quadrature to confirm any candidate before recalculating source power.

Reference: [sunlight interferometry experiment](https://imaging.cs.cmu.edu/sunlight_interferometry/).
Alternative incoherent architectures exist, but these results retain the project's signed-field/homodyne architecture.
[Incoherent intensity transformation research](https://www.nature.com/articles/s41377-023-01234-y).

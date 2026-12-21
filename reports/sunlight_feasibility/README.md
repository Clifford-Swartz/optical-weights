# Filtered sunlight: first-pass feasibility budget

> Exposure estimates below use the initial guessed encoder transmission. See [the explicit photon/noise study](../sunlight_noise/README.md) for the revised comparison.

This is a conditional radiometry/readout estimate, not a sunlight wave-optics result or a fabrication gate.
The saved ideal monochromatic matrix is held fixed; larger geometries have NOT been recompiled or validated.

## Existing project evidence

- Source run: `runs/capacity_smollm_q/24e9d8efd1`; 576 x 576, 4 plates.
- Recomputed activation error: 0.049045; INT4-RTN: 0.089083; GPTQ4: 0.041138.
- Useful complex-mode efficiency eta: 0.00010389629; real-quadrature efficiency: 9.2599312e-05.
- These are saved simulation results, not physical measurements. Ideal error already exceeds GPTQ4: more exposure cannot beat that baseline.

## Explicit assumptions

- Sun is a uniform 5778 K blackbody disk. No measured spectrum or local weather is used.
- Atmospheric transmission 0.5, filter/collector transmission 0.5, spatial-mode coupling 0.5: illustrative factors, not measured specifications.
- 940 nm is not an optimized solar operating wavelength; real atmospheric absorption must be integrated using a measured/direct-normal spectrum.
- Collector diameter 100 mm; one spatial mode and one polarization. Power uses min(A*Omega, lambda^2).
- Filter is a narrow top-hat. Coherence calculation approximates it as rectangular in frequency.
- Detector QE 0.7; signal-arm/modulator transmission 0.5; reference-arm transmission 0.8.
- Shot-optimal signal fraction 0.992006; remaining source light feeds the reference shared by all outputs.
- Compare ideal zero-read-noise detection and 3 electrons RMS per port per exposure. This unit differs from NoiseConfig.read_noise.
- Laser power is measured at the same plane before signal/reference splitting; no laser electrical efficiency is assumed.
- Perfect spatial matching, path matching, balanced detection, stable inputs, and calibrated detector gain.
- Thermal intensity noise g/(Delta_nu*t) included without source-monitor normalization; all plotted times exceed many coherence times.
- ADC, saturation, dark current, background light, tracking jitter, electronics bandwidth and fabrication errors omitted.

## Exposure to match the saved INT4-RTN activation error

| Source | Power before arm split | Read noise per port | Exposure |
|---|---:|---:|---:|
| Sun 1 nm; read 0 e- | 6.82e-10 W | 0 e- | 0.252338 s |
| Sun 1 nm; read 3 e- | 6.82e-10 W | 3 e- | 0.253048 s |
| Sun 0.1 nm; read 0 e- | 6.82e-11 W | 0 e- | 2.52338 s |
| Sun 0.1 nm; read 3 e- | 6.82e-11 W | 3 e- | 2.53048 s |
| Sun 0.01 nm; read 0 e- | 6.82e-12 W | 0 e- | 25.2338 s |
| Sun 0.01 nm; read 3 e- | 6.82e-12 W | 3 e- | 25.3048 s |
| Laser 1 mW; read 0 e- | 0.001 W | 0 e- | 1.72107e-07 s |
| Laser 1 mW; read 3 e- | 0.001 W | 3 e- | 1.72591e-07 s |

These are exposure-only matrix-vector times, not model-token latency or achieved throughput.
Longer exposures cannot repair wavelength/angle-dependent matrix distortion or the existing fabrication-noise failure.

![Exposure and collector curves](exposure_budget.png)

## Enlarging the same nominal free-space layout

Using d_unit=P*pitch^2/lambda and five unit gaps (the saved run has d_rel=1):

| Pixel pitch | Active plate width | Each unit gap | Total free-space path |
|---|---:|---:|---:|
| 7.52 um | 4.332 mm | 0.03465 m | 0.1733 m |
| 25 um | 14.400 mm | 0.383 m | 1.915 m |
| 50 um | 28.800 mm | 1.532 m | 7.66 m |
| 100 um | 57.600 mm | 6.128 m | 30.64 m |

These are geometry calculations only. Compact gaps require reoptimization, different optics, or smaller tiles.

## Path matching (single scalar path difference only)

| Bandwidth | OPD for 99% visibility | Visibility at 1 mm OPD |
|---|---:|---:|
| 1 nm | 0.068998 mm | 0.11311 |
| 0.1 nm | 0.68998 mm | 0.97906 |
| 0.01 nm | 6.8998 mm | 0.99979 |

Physical machine length is not the OPD. A reference can match the nominal common path; path differences between diffracted contributions still matter.
The simulator drops the propagation carrier at a single wavelength; a future spectral calculation must restore relative signal/reference path phases.

## Reproduce

`scripts/wsl python -m owc.illumination`

CSV contains every plotted point; JSON contains settings, computed values and SHA256 fingerprints of the input files.
Run with --help to change transmission factors, collector diameter, laser power or assumed read noise.

## What to simulate next

1. Trace correlated signal/reference fields over wavelength, retaining relative carrier phase; sum detection statistics across incoherent spectral samples.
2. Integrate illumination angles as mutually incoherent modes with their corresponding reference fields. Do not coherently add sunlight from unrelated angles.
3. Recompile enlarged small tiles; include actual relief dispersion and measured manufacturing tolerances.
4. Replace blackbody/flat atmosphere factors with a resolved direct-normal solar spectrum and measured filter curves.
5. Bench-test transmitted power and interference visibility before committing to a large collector.

## Sources

- [Sunlight interferometry experiment](https://imaging.cs.cmu.edu/sunlight_interferometry/)
- [ASTM G173 reference spectra (conditions, direct vs global)](https://www.nlr.gov/grid/solar-resource/spectra-am1.5)

Equations are derived in owc/illumination.py. No solar data or component specifications were downloaded for this calculation.

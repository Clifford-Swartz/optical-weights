# Sunlight photons and readout noise

## Plain-language finding

Sunlight can supply ample TOTAL photons. This design reads signed answers by comparing the signal with one spatial reference mode. The source power correlated with that one reference is the limiting quantity.
A 10 cm collector supplies about 1.6 mW after this 2 nm band, one polarization and 50% optical transmission in the reference spectrum. Its optimistic one-mode power limit is about 2.6 nW. Focusing changes area and angle together; it cannot passively merge arbitrary independent modes into a brighter copy of one mode.
The two-power distinction is essential: the broad signal beam can retain a correct ensemble-mean answer while most extra power supplies no additional first-order correlation with the filtered reference.
For the modeled 2.17 mm square aperture, allowing the broad signal beam increases total input power by about 360 times, but the reference-only construction takes about 113 seconds versus about 92 seconds with both arms mode filtered.
Those seconds are for one 576 x 576 matrix-vector calculation with the simple passive mask. Ideal lossless input shaping lowers the modeled solar time to about 0.069 seconds; it does not establish an affordable input encoder or a full-model token rate.

## Model scope

This supersedes exposure claims made with a guessed 50% input-encoding transmission. It is still a conditional model, not hardware validation.
The original calculation's restrictive whole-beam filter was an architecture choice. This study also counts a broad signal beam with only a projected reference.

## What is being counted

Total incident photons, signal photons after the actual passive input mask, photons reaching detector regions, reference-mode photons, signal/reference cross correlation, shot noise, thermal excess noise and per-exposure read noise.
Extra unmatched photons do not necessarily spoil the mean answer, but they can increase shot noise. Retained reference power is not itself the full information budget.

## Common assumptions

- optical_transmission: 0.5
- qe: 0.7
- signal_arm_t: 0.8
- reference_arm_t: 0.8
- read_electrons_per_port: 3.0
- source_radius_rad: 0.00465
- source_polarizations: 1
- spectrum: ASTM G173-03 direct column, piecewise linear interpolation
- spectral_resolution_notice: Reference table is 1 nm near 940 nm; sub-nm spectral features are unresolved.
- Active square width 2.1658 mm; 64 calibration and 64 validation vectors.
- Uniform-beam passive-mask transmission: median 0.07064%, range 0.05052-0.1287%.
- This loss applies to both source types in this comparison. A different encoder could improve it.
- Lossless-encoder rows are optimistic single-mode input-shaping bounds, not a demonstrated affordable component.

## Results

| Source | Total source power | Equivalent power in reference mode before splitting | Ideal error floor | Exposure to target |
|---|---:|---:|---:|---:|
| Sun 0.5 nm; reference filter only | 2.5447e-07 W | 6.9252e-10 W | 5.577% | 255.64 s |
| Sun 0.5 nm; both arms mode filtered | 7.0568e-10 W | 7.0568e-10 W | 4.943% | 220.62 s |
| Sun 1 nm; reference filter only | 4.9709e-07 W | 1.3528e-09 W | 5.7% | 138.95 s |
| Sun 1 nm; both arms mode filtered | 1.3785e-09 W | 1.3785e-09 W | 5.078% | 119.45 s |
| Sun 2 nm; reference filter only | 9.468e-07 W | 2.5767e-09 W | 6.756% | 112.65 s |
| Sun 2 nm; both arms mode filtered | 2.6256e-09 W | 2.6256e-09 W | 6.232% | 92.499 s |
| Sun 2 nm; mode filtered, lossless encoder | 2.6256e-09 W | 2.6256e-09 W | 6.232% | 0.069263 s |
| Laser 1 mW | 0.001 W | 0.001 W | 4.907% | 0.00015222 s |
| Laser 1 mW; lossless encoder | 0.001 W | 0.001 W | 4.907% | 1.1402e-07 s |

Target: 9.0132% relative activation error, matched to INT4-RTN on these validation vectors.
Every source has its gain calibrated on separate calibration vectors. Split ratios are optimized for the target exposure.
Times exclude loading inputs, ADC bandwidth, attention, nonlinear operations and other model layers.

![Photon budget](photon_budget.png)

## Why more sunlight may not increase this readout's information rate

A larger collector can gather more total power. At fixed beam area that entails a larger angular spread; keeping both unchanged would violate radiance conservation.
This architecture uses a single spatial reference mode. Increasing angular mode count raises total power but lowers the fraction coupled into that reference mode. Their product tends toward the source brightness per mode.
The filtered-reference construction can preserve the ensemble-mean answer while this saturation still applies. It does not make all of the broad beam equivalent to one brighter coherent beam.
A design that uses many modes as independent useful calculation/readout channels is a different possibility; this one-reference model does not rule it out.

## Numerical checks

```json
{
  "central_draws": 16,
  "endpoint_draws": 4,
  "independent_half_bucket_ratio": 1.0579977090360886,
  "endpoint_checks": [
    {
      "offset_nm": -1.0,
      "mode_ratio": 0.9551177338798307,
      "bucket_ratio": 1.005255009012981
    },
    {
      "offset_nm": 1.0,
      "mode_ratio": 0.9558269802312434,
      "bucket_ratio": 0.9965410185043109
    }
  ],
  "analytic_reference_fraction": 0.0027214817475281726,
  "fft_reference_fraction_pad4": 0.002725015782288311,
  "fft_reference_fraction_pad8": 0.0027205605019864445,
  "bucket_mc_relative_sem": 0.07284837627491153
}
```

## Limitations

- Frozen scalar nondispersive plates; not a full LLM or a fabricated device.
- Thermal signal intensities sampled at central wavelength, endpoint checks bound this approximation.
- Source Gaussian fields sampled on plate-pixel grid then interpolated to field grid.
- Uniform single-mode reference projection and ideal reference redistribution over output regions.
- Exact passive-mask scaling under a uniform beam; alternative encoders can change transmission.
- No dark current, ADC clipping, background daylight leaking around the optical path, drift, weather, tracking or fabrication errors.
- Exposure-only expected relative RMS criterion; not token latency, worst-case error or guaranteed throughput.

## Sources and reproduction

- [ASTM reference conditions and direct/global distinction](https://www.nlr.gov/grid/solar-resource/spectra-am1.5).
- [Pinned pvlib copy of the NREL-origin reference data](https://raw.githubusercontent.com/pvlib/pvlib-python/v0.14.0/pvlib/data/ASTMG173.csv).
- [Mode-selective homodyne detection theory](https://doi.org/10.1103/PhysRevA.96.063829).
- [Illumination throughput and etendue](https://optics.ansys.com/hc/en-us/articles/42661769138451-Background-theory-and-concepts-of-illumination-design).
- Solar data provenance and checksum: summary.json and data/solar_reference/provenance.json.
- Reproduce: scripts/wsl python -m owc.solar_noise.
- Cached wave statistics: runs/_solar_noise/v1. No pretrained plates were changed.

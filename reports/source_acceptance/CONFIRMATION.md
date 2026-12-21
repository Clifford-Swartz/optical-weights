# Source acceptance: confirmed bands and physical reference filtering

The follow-up [photon/noise study](../sunlight_noise/README.md) evaluates exposure time for this reference arrangement.

Validation target: 0.090132. 64 calibration and 64 held-out input vectors.
The spectral and angular screening is in README.md. Its fixed reference has idealized angle-independent coupling.
Here the reference is explicitly projected onto a uniform spatial mode over the input square aperture.
The ensemble-mean signal/reference correlation is propagated using the analytical mutual coherence of an angular disk.

## Spectral quadrature check (on axis)

| Full band | Coarse error | Refined error |
|---|---:|---:|
| 2 nm | 0.064071 | 0.063269 |
| 4 nm | 0.148686 | 0.149797 |

## Angular disk with a physical reference-mode projection

| Half-angle | Mean calculation error | Reference power retained |
|---|---:|---:|
| 0 mrad | 0.049071 | 1 |
| 0.03 mrad | 0.049117 | 0.992176 |
| 0.1 mrad | 0.051305 | 0.916866 |
| 0.3 mrad | 0.117540 | 0.481174 |
| 1 mrad | 0.106144 | 0.0543797 |
| 4.65 mrad | 0.055436 | 0.00272148 |

Double-resolution covariance at 4.65 mrad: error 0.055434, reference fraction 0.00272144.

## Joint 2 nm spectral band and 0.1 mrad angular disk

| Spectral quadrature nodes | Mean calculation error | Reference power retained |
|---|---:|---:|
| 3 | 0.064823 | 0.916866 |
| 5 | 0.064888 | 0.916866 |

## Interpretation

Accuracy is only half the acceptance question. Broader light is useful only if its improved photon rate outweighs reduced interference signal and additional noise.
A reference spatial filter can allow a broader incident angular distribution without giving every incoming mode an equally strong reference.
These results do not establish faster sunlight inference. Recompute noise and radiometry for the explicit reference construction.

- Scalar nondispersive frozen plates; no detector/photon/fabrication noise.
- Reference fraction is the fraction of reference-arm light surviving projection, not total-system optical efficiency.
- Accepting extra angles can preserve mean accuracy while adding unreferenced signal/background noise.
- A real reference relay, solar radiometry and a noise model must be specified before revising exposure times.

Code: owc/source_covariance.py. Reproduce with scripts/wsl python -m owc.source_covariance.

## Full solar angular disk plus the 2 nm band

Analytic angular covariance plus five spectral quadrature nodes gives error 0.068271 versus target 0.090132.

The projected reference retains 0.2721% of reference-arm power. This is not the fraction of all incident solar power converted into useful computation.

This passes only a mean-response test under the stated ideal construction. Its shot noise, thermal excess noise, detector noise and unreferenced signal background are not evaluated here. Earlier exposure estimates must not be treated as predictions for this construction.

![Confirmed acceptance](confirmed_acceptance.png)

Reproduce this final check with scripts/wsl python scripts/confirm_solar_disk.py.

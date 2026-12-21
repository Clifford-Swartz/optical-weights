"""Construction sweeps around a specified manufactured nominal device.

The expected edge profile is part of the nominal plant, not a random assembly
error. Keep it fixed while varying other sources. Factory calibration fits one
gain per device; drift evaluation keeps the nominal manufactured-device gain.
"""
from dataclasses import replace
import math
from .config import NoiseConfig

FACTORS = ('etch_sigma', 'level_offset', 'shift_px', 'rotation_mrad',
           'gap_rel', 'wavelength_drift', 'edge_rounding')


def isolated_profile(training, factor, multiplier):
    if factor not in FACTORS or not math.isfinite(multiplier) or multiplier < 0:
        raise ValueError('unknown factor or invalid multiplier')
    values = dict(edge_rounding=training.edge_rounding, edge_model=training.edge_model)
    values[factor] = getattr(training, factor)*multiplier
    return NoiseConfig(**values)


def combined_profile(training, multiplier):
    if not math.isfinite(multiplier) or multiplier < 0:
        raise ValueError('invalid multiplier')
    values = {f: getattr(training, f)*multiplier for f in FACTORS if f != 'edge_rounding'}
    return NoiseConfig(**values, edge_rounding=training.edge_rounding, edge_model=training.edge_model)


def sampled_pass_bracket(points, threshold=1.):
    """Contiguous sampled pass interval from zero; never interpolate a limit.

    Points are (nonnegative physical magnitude, descriptive p95 error ratio).
    A failed nominal point means no tolerance has been established. Later
    islands of success do not repair that failure or imply monotonic behavior.
    """
    ordered=sorted(points)
    if not ordered or ordered[0][0] != 0 or len({p[0] for p in ordered}) != len(ordered):
        raise ValueError('unique magnitudes starting at zero required')
    if any(not math.isfinite(x) or not math.isfinite(y) or x < 0 or y < 0 for x,y in ordered):
        raise ValueError('finite nonnegative observations required')
    if ordered[0][1] > threshold:
        return dict(nominal_passes=False, largest_tested_pass=None, first_tested_failure=0., censored=False)
    previous=0.
    for magnitude,ratio in ordered[1:]:
        if ratio > threshold:
            return dict(nominal_passes=True,largest_tested_pass=previous,
                        first_tested_failure=magnitude,censored=False)
        previous=magnitude
    return dict(nominal_passes=True,largest_tested_pass=previous,first_tested_failure=None,censored=True)

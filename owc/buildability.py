"""Dimensionally controlled geometry / fabrication-noise experiment definitions.

Absolute errors are held in metres; scale-relative errors are held in pixels and
fractions of each gap. Neither profile is a claim about a manufacturer's process.
All phase/depth and rotation errors remain unchanged when lateral pitch grows.
"""
from dataclasses import replace, asdict
import math
from .config import OpticsConfig, NoiseConfig


def geometry(base, scale=1., gap_strategy='quadratic'):
    if not math.isfinite(scale) or scale <= 0 or gap_strategy not in ('fixed','quadratic'):
        raise ValueError('invalid geometry comparison')
    if isinstance(base.d_rel,(list,tuple)) or base.d0_rel is not None or base.dK_rel is not None:
        raise ValueError('this controlled comparison requires equal baseline gaps')
    return replace(base,pitch_wl=base.pitch_wl*scale,
                   d_rel=base.d_rel if gap_strategy=='quadratic' else base.d_rel/scale**2)


def noise_profile(reference, actual, family='absolute', severity=1.):
    if family not in ('absolute','relative') or not math.isfinite(severity) or severity<0:
        raise ValueError('invalid construction-error profile')
    pitch_ratio=reference.pitch/actual.pitch
    # Equal gaps let one gap_rel describe a fixed absolute spacing uncertainty.
    gap_ratio=reference.gaps()[0]/actual.gaps()[0]
    lateral=pitch_ratio if family=='absolute' else 1.
    gap=gap_ratio if family=='absolute' else 1.
    return NoiseConfig(etch_sigma=.05*severity,level_offset=.05*severity,
                       shift_px=.25*lateral*severity,rotation_mrad=.5*severity,
                       gap_rel=.005*gap*severity,wavelength_drift=1e-10*severity,
                       edge_rounding=.1*lateral*severity,edge_model='cell')


def physical_profile(optics, noise):
    return dict(shift_bound_um=noise.shift_px*optics.pitch*1e6,
                edge_sigma_um=noise.edge_rounding*optics.pitch*1e6,
                gap_bound_um=noise.gap_rel*optics.gaps()[0]*1e6,
                etch_phase_sigma_rad=noise.etch_sigma,
                level_offset_bound_rad=noise.level_offset,
                rotation_bound_mrad=noise.rotation_mrad,
                wavelength_bound_nm=noise.wavelength_drift*1e9)


def conditions():
    return [dict(name='original_'+mode,scale=1.,gap_strategy='quadratic',noise_aware=aware)
            for mode,aware in [('clean',False),('noise_trained',True)]] + [
        dict(name='large_'+gap+'_'+mode,scale=4.,gap_strategy=gap,noise_aware=aware)
        for gap in ('fixed','quadratic') for mode,aware in [('clean',False),('noise_trained',True)]]

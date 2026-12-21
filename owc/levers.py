"""Frozen complex-transfer experiments with explicit calibration and energy units.

No wavelength/geometry changes can be inferred from C alone. Those require the
wave solver. The functions here describe ideal coherent homodyne readout plus
specified impairments, not VCSEL dynamics or a commercially available encoder.
"""
from __future__ import annotations

import math
import numpy as np


def fit_gain(pred, target):
    p, t = np.asarray(pred, dtype=float), np.asarray(target, dtype=float)
    den = np.sum(p*p)
    if den <= 0 or p.shape != t.shape:
        raise ValueError("nonzero, shape-matched calibration arrays required")
    return float(np.sum(p*t)/den)


def relative_error(pred, target):
    p, t = np.asarray(pred), np.asarray(target)
    den = np.linalg.norm(t)
    if p.shape != t.shape or den <= 0:
        raise ValueError("nonzero, shape-matched target required")
    return float(np.linalg.norm(p-t)/den)


def fixed_score(pred, target, gain, int4_error):
    e = relative_error(np.asarray(pred)*gain, target)
    return dict(error=e, int4_ratio=e/int4_error,
                matches_int4=e <= int4_error, g2_screen=e <= 1.5*int4_error)


def quantize_midrise(y, full_scale, bits):
    """ADC output in the SAME units as input; finite per-channel ranges allowed."""
    if not isinstance(bits, int) or bits < 1 or np.any(np.asarray(full_scale) <= 0):
        raise ValueError("positive ADC bit count and range required")
    y, r = np.asarray(y), np.asarray(full_scale)
    step = 2*r/(1 << bits)
    code = np.clip(np.floor((y+r)/step), 0, (1 << bits)-1)
    return -r+(code+.5)*step


def clipping_stats(y, full_scale):
    y, r = np.asarray(y), np.asarray(full_scale)
    excess = np.maximum(np.abs(y)-r, 0)
    return dict(sample_fraction=float(np.mean(np.abs(y)>r)),
                relative_clipping_error=float(np.linalg.norm(excess)/max(np.linalg.norm(y), 1e-30)),
                peak_over_range=float(np.max(np.abs(y)/r)))


def magnitude_encode(x, bits=4, mode="field"):
    """16 magnitude states PLUS an ideal sign channel for bits=4.

    These are not 16 signed states. Intensity-mode calibration chooses the
    nearest physically available FIELD level sqrt(k/Q), not a power-linear LUT.
    Per-vector absmax normalization follows the repo's source-power convention.
    """
    if bits < 1 or mode not in ("field", "brightness_unaware", "intensity_calibrated"):
        raise ValueError("invalid magnitude encoder")
    x = np.asarray(x, dtype=float)
    amax = np.max(np.abs(x), axis=-1, keepdims=True)
    a = np.abs(x)/np.maximum(amax, 1e-30)
    q = (1 << bits)-1
    if mode == "field":
        encoded = np.floor(a*q+.5)/q
    elif mode == "brightness_unaware":
        encoded = np.sqrt(np.floor(a*q+.5)/q)
    else:
        levels = np.sqrt(np.arange(q+1)/q)
        idx = np.searchsorted((levels[:-1]+levels[1:])/2, a)
        encoded = levels[idx]
    return np.sign(x)*encoded*amax


def signed_encode(x, bits):
    """Same bipolar state convention as owc.noise.apply_dac (zero exact)."""
    if bits < 2:
        raise ValueError("signed DAC requires >=2 bits")
    x = np.asarray(x, dtype=float)
    a = np.max(np.abs(x), axis=-1, keepdims=True)
    q = (1 << (bits-1))-1
    return np.where(a>0, a*np.rint(x/np.maximum(a, 1e-30)*q)/q, 0)


def outlier_split(x, w, indices):
    """Zero selected optical input columns and compute ONLY their digital term.

    Selection must be frozen from calibration. This is not a free correction:
    W[:, indices] must reside electronically, and its MACs/read traffic are paid.
    """
    x, w = np.asarray(x), np.asarray(w)
    idx=np.asarray(indices,dtype=int)
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("incompatible inputs / weights")
    if len(np.unique(idx)) != len(idx) or np.any(idx<0) or np.any(idx>=x.shape[1]):
        raise ValueError("invalid bypass channel indices")
    optical=x.copy();optical[:,idx]=0
    digital=x[:,idx]@w[:,idx].T
    return optical,digital


def homodyne_draw(c, c_cal, photons, read_noise=0., phase_jitter=0., seed=0):
    """Ideal strong-LO quadrature model, matching repo noise units.

    photons is the mean detected SIGNAL mode count on calibration vectors.
    Shot variance = 1/4 in sqrt-photon field units. The same noise stream at
    every photon setting enables paired comparisons. LO saturation, RIN,
    bandwidth, responsivity and finite-pulse photon counting are not modeled.
    """
    if photons <= 0 or read_noise < 0 or phase_jitter < 0:
        raise ValueError("invalid homodyne parameters")
    power = float(np.mean(np.abs(c_cal)**2))
    if power <= 0:
        raise ValueError("nonzero calibration mode power required")
    alpha = math.sqrt(photons/power)
    gen = np.random.default_rng(seed)
    theta = gen.normal(size=(len(c),1))*phase_jitter
    y = np.real(c*np.exp(-1j*theta))
    return y+gen.normal(size=np.shape(c))*math.sqrt(.25+read_noise**2)/alpha


def summarize_draws(errors, int4_error):
    e = np.asarray(errors, dtype=float)
    if not len(e) or not np.isfinite(e).all() or int4_error <= 0:
        raise ValueError("finite errors and positive baseline required")
    return dict(n=int(len(e)), median_error=float(np.median(e)),
                p95_error=float(np.quantile(e,.95)),
                median_ratio=float(np.median(e)/int4_error),
                p95_ratio=float(np.quantile(e,.95)/int4_error),
                fraction_matching_int4=float(np.mean(e <= int4_error)),
                fraction_g2_screen=float(np.mean(e <= 1.5*int4_error)))


def transition_field(previous, target, elapsed, tau_amp, tau_phase,
                     phase_jump=0.0):
    """Synthetic first-order settling hypothesis, NOT a device fit.

    Includes coherent residual from the previous field and an extra common
    route-phase transient. Useful for designing a measurable step experiment.
    """
    if elapsed < 0 or tau_amp <= 0 or tau_phase <= 0:
        raise ValueError("invalid settling parameters")
    a = math.exp(-elapsed/tau_amp)
    return (target+(previous-target)*a)*np.exp(1j*phase_jump*math.exp(-elapsed/tau_phase))

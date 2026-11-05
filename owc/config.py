"""Experiment configuration.

One dataclass per concern, nested into RunConfig. A YAML sweep file is a base RunConfig dict plus
dotted-key overrides (see owc/runner.py).

Units: SI metres / radians unless the field name says otherwise.
  *_rel  -> units of d_unit = P * pitch**2 / wavelength (distance at which one pixel's
            diffraction spreads across the whole plate)
  *_px   -> plate pixels
  *_wl   -> wavelengths
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Optional, Union, get_type_hints


@dataclass
class OpticsConfig:
    """Geometry and discretisation of one optical block (encoder -> K plates -> detector)."""

    wavelength: float = 940e-9          # design wavelength (m)
    pitch_wl: float = 4.0               # plate pixel pitch in wavelengths (pitch = pitch_wl * wavelength)
    P: int = 256                        # plate pixels per side (input and detector planes are P x P too)
    K: int = 4                          # number of phase plates
    oversample: int = 2                 # field samples per plate pixel, per axis
    pad_factor: int = 2                 # field grid side n = P * oversample * pad_factor
    d_rel: Union[float, list] = 1.0     # gap(s) in d_unit; scalar -> all K+1 gaps; list -> len K+1
    d0_rel: Optional[float] = None      # override for input plane -> plate 1
    dK_rel: Optional[float] = None      # override for plate K -> detector plane
    band_limit: bool = True             # Matsushima band-limited angular spectrum
    levels: int = 16                    # phase levels L per plate pixel; 0 = continuous
    aperture: str = "opaque"            # field outside the P x P plate region is blocked at every plate
    encoding: str = "signed"            # "signed": real signed amplitude per macro-pixel
                                        # "pair":   dual rail, x+ on a 0-phase half, x- on a pi-step half
    in_arrangement: str = "square"      # "square" | "hex"   (macro-pixel lattice)
    pair_layout: str = "interleaved"    # "interleaved" (A|B halves of one cell) | "split" (A half-plane, B half-plane)
    in_fill: float = 0.5                # macro-pixel side / cell side
    out_fill: float = 0.5               # detector region side / cell side
    out_arrangement: str = "square"     # "square" | "hex"
    ref_phase: float = 0.0              # homodyne reference phase theta_ref (rad)
    dtype: str = "complex64"            # field dtype: complex64 | complex128

    @property
    def pitch(self) -> float:
        return self.pitch_wl * self.wavelength

    @property
    def d_unit(self) -> float:
        return self.P * self.pitch ** 2 / self.wavelength

    @property
    def n(self) -> int:
        """Field grid samples per side (padded)."""
        return self.P * self.oversample * self.pad_factor

    @property
    def dx(self) -> float:
        """Field sample spacing (m)."""
        return self.pitch / self.oversample

    @property
    def plate_samples(self) -> int:
        """Samples per side covered by the P x P plate region."""
        return self.P * self.oversample

    @property
    def plate_offset(self) -> int:
        """Index of the first plate-region sample along each axis of the n x n grid."""
        return (self.n - self.plate_samples) // 2

    def gaps(self) -> list:
        """K+1 free-space distances in metres: [d0 (input->plate 1), d1, ..., dK (plate K->detector)]."""
        if isinstance(self.d_rel, (list, tuple)):
            rel = [float(v) for v in self.d_rel]
            if len(rel) != self.K + 1:
                raise ValueError(f"d_rel list must have K+1={self.K + 1} entries, got {len(rel)}")
        else:
            rel = [float(self.d_rel)] * (self.K + 1)
        if self.d0_rel is not None:
            rel[0] = float(self.d0_rel)
        if self.dK_rel is not None:
            rel[-1] = float(self.dK_rel)
        return [r * self.d_unit for r in rel]

    def free_phases_per_weight(self, m: int, n: int) -> float:
        return self.K * self.P ** 2 / float(m * n)


@dataclass
class CompileConfig:
    """Phase-plate training (section 5)."""

    objective: str = "activation"       # "matrix" (x ~ N(0, I)) | "activation" (x = captured activations)
    steps: int = 2000
    batch: int = 32                     # input vectors per step
    lr: float = 0.05                    # Adam lr on phases (rad)
    lr_final_frac: float = 0.05         # cosine decay to lr * lr_final_frac
    warmup_steps: int = 50
    init: str = "random"                # "random" | "zeros" | "wfm" (wavefront matching warm start)
    init_scale: float = 1.0             # random init: phi ~ U(0, 2*pi*init_scale)
    wfm_iters: int = 20                 # wavefront-matching sweeps for init="wfm"
    anneal_start: float = 0.3           # fraction of steps where quantisation blend beta starts rising from 0
    anneal_end: float = 0.7             # beta = 1 (fully quantised, STE) from this fraction on
    gain: str = "global"                # "global" scale s | "per_channel" detector gains
    noise_train: bool = False           # inject RunConfig.noise static perturbations during training
    noise_train_scale: float = 1.0      # multiply injected noise severities by this during training
    eval_every: int = 250
    eval_samples: int = 2048            # held-out activation vectors (or Gaussian probes) for eval
    prune: bool = True                  # auto-prune clearly losing runs
    prune_at: float = 0.2               # fraction of steps at which to check
    prune_factor: float = 3.0           # stop if err > prune_factor * baseline (INT4 RTN) err
    checkpoint_every: int = 500
    grad_checkpoint: bool = False       # torch.utils.checkpoint per plate (memory for big P)
    probe_chunk: int = 64               # unit-vector probes per batch when extracting W_opt
    seed: int = 0
    # ---- appended by the integration step (owc.compile refinement stage) ----
    refine_oversample: int = 0          # > 0: after the main compile, fine-tune the same plates on a field grid
                                        # with this oversample (a converged grid; os=2 aliases the sharp pixel
                                        # edges, see owc/compile.py "Grid refinement"); 0 = off
    refine_steps: int = 0               # training steps of the refinement stage (quantised plates, STE)
    refine_lr_frac: float = 0.2         # refinement learning rate = lr * refine_lr_frac
    refine_batch: int = 0               # refinement batch (0 = compile.batch); finer grids cost os^2 memory


@dataclass
class NoiseConfig:
    """Fabrication / detection error models (section 7). Every field defaults to 'ideal'.

    Static fields are drawn once per Monte Carlo device draw (one fabricated/assembled device);
    dynamic fields are drawn on every inference.
    """

    # ---- static (per device) ----
    etch_sigma: float = 0.0             # per-pixel Gaussian phase error, sigma (rad)
    level_offset: float = 0.0           # systematic per-level offset ~ U(-a, a) (rad), one per level index
    shift_px: float = 0.0               # lateral misalignment per plate, each axis ~ U(-a, a) (plate pixels)
    rotation_mrad: float = 0.0          # plate rotation ~ U(-a, a) (mrad)
    gap_rel: float = 0.0                # gap error, each gap scaled by (1 + U(-a, a))
    wavelength_drift: float = 0.0       # operating wavelength = design + U(-a, a) (m)
    edge_rounding: float = 0.0          # Gaussian low-pass on etch-depth map, sigma = edge_rounding * pitch
    enc_amp_sigma: float = 0.0          # per-macro-pixel amplitude gain error (relative, Gaussian)
    enc_phase_sigma: float = 0.0        # per-macro-pixel phase error (rad, Gaussian)
    ref_phase_sigma: float = 0.0        # static signal/reference phase offset (rad, Gaussian)
    # ---- dynamic (per inference) ----
    enc_bits: int = 0                   # input DAC bits (per-vector absmax scaling); 0 = ideal
    photons: float = 0.0                # mean photons per detection (mean |c_k|^2 over outputs, calib set); 0 = no shot noise
    read_noise: float = 0.0             # detector electronic noise std, in sqrt-photon units (shot noise std = 0.5)
    adc_bits: int = 0                   # output ADC bits; 0 = ideal
    adc_clip: float = 4.0               # ADC full scale = adc_clip * RMS(y) on the calibration set
    ref_phase_jitter: float = 0.0       # dynamic reference phase jitter per inference (rad, Gaussian)
    # ---- post-fabrication calibration ----
    recalibrate: str = "scale"          # "none" | "scale" (refit global s per device) | "per_channel"
    # ---- appended by owc/noise.py ----
    edge_model: str = "cell"            # edge_rounding discretisation: "cell" = exact cell average of exp(i * blurred
                                        # depth), converged at any oversample (owc.noise.RoundedEdges); "blur" = the
                                        # DeviceDraw.edge_sigma_px sample blur, unresolved below ~1 sample


@dataclass
class BenchConfig:
    """Stage 2 bench emulation (section 7, bench mode): SLM plates + DMD input + camera readout."""

    wavelength: float = 940e-9
    slm_pitch: float = 8e-6             # e.g. Holoeye PLUTO-2.1 class
    slm_pixels: list = field(default_factory=lambda: [1920, 1080])
    slm_bits: int = 8                   # gray levels in the phase LUT
    slm_lut_error: float = 0.05         # RMS deviation of the true phase response from the calibrated LUT (rad)
    slm_fill: float = 0.93              # area fill factor
    slm_crosstalk_px: float = 0.3       # fringing-field low-pass, Gaussian sigma in SLM pixels
    flicker_rad: float = 0.05           # peak phase ripple from LC flicker
    flicker_hz: float = 120.0           # 60-180 Hz
    exposure_s: float = 1e-3
    dmd_pitch: float = 7.56e-6
    dmd_group: int = 4                  # G x G mirrors per input macro-pixel -> G*G + 1 amplitude levels
    dmd_sign: str = "pair"              # "pair" (dual rail with SLM pi step) | "bias" (offset + digital subtraction)
    cam_bits: int = 12
    cam_full_well_e: float = 10000.0
    cam_read_e: float = 2.5             # read + dark noise, electrons RMS
    cam_qe: float = 0.3                 # quantum efficiency at the operating wavelength
    phase_steps: int = 2                # reference phase steps per readout (2: 0/pi, 4: 0/pi/2/pi/3pi/2)
    photons: float = 1000.0             # mean signal photons per detection region per frame


@dataclass
class MatrixSpec:
    """Which matrix to compile (section 6)."""

    source: str = "synthetic"           # "synthetic" | "smollm2" | "llama32_1b" | "mimo" | "file"
    kind: str = "gaussian"              # synthetic: gaussian | orthogonal | lowrank | heavytail
    m: int = 256                        # synthetic rows (outputs)
    n: int = 256                        # synthetic cols (inputs)
    rank: int = 32                      # synthetic lowrank
    alpha: float = 1.0                  # synthetic heavytail: singular values ~ (i+1)^-alpha
    layer: int = 0                      # model layer index
    name: str = "q_proj"                # q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
    block: Optional[list] = None        # [row0, col0, m, n] sub-block of the matrix (tiling experiments)
    path: Optional[str] = None          # source="file": .pt/.npy with W (and optional X)
    n_act_train: int = 8192             # captured activation vectors for training
    n_act_eval: int = 2048              # held-out activation vectors for evaluation
    seed: int = 0


@dataclass
class RunConfig:
    name: str = "run"
    matrix: MatrixSpec = field(default_factory=MatrixSpec)
    arch: str = "A"                     # A multiplate | B svd | C lowrank | D fourier
    arch_params: dict = field(default_factory=dict)   # B: {K1, K2}; C: {rank, residual_bits, inner_arch}
    optics: OpticsConfig = field(default_factory=OpticsConfig)
    compile: CompileConfig = field(default_factory=CompileConfig)
    noise: Optional[NoiseConfig] = None
    mc_draws: int = 0                   # Monte Carlo device draws for the noise evaluation (>= 32 for G2)
    tile: Optional[int] = None          # split W into tile x tile blocks, one optical block each
    bench: Optional[BenchConfig] = None
    export_gds: bool = False
    notes: str = ""                     # free text, excluded from the hash
    # ---- appended by the integration step ----
    check_oversample: Optional[int] = None   # evaluate the finished plates on a finer field grid (transfer check,
                                             # owc.transfer): None = auto (4 when the final compile grid is
                                             # coarser than 4 and the check grid has n <= 8192), 0 = off,
                                             # k = this oversample. Evaluation only (not in the compile key).


# --------------------------------------------------------------------------------------------
# dict <-> dataclass, dotted overrides, hashing
# --------------------------------------------------------------------------------------------

_NESTED = {
    "matrix": MatrixSpec,
    "optics": OpticsConfig,
    "compile": CompileConfig,
    "noise": NoiseConfig,
    "bench": BenchConfig,
}


def to_dict(cfg: Any) -> Any:
    if is_dataclass(cfg):
        return {f.name: to_dict(getattr(cfg, f.name)) for f in fields(cfg)}
    if isinstance(cfg, (list, tuple)):
        return [to_dict(v) for v in cfg]
    if isinstance(cfg, dict):
        return {k: to_dict(v) for k, v in cfg.items()}
    return cfg


def _build(cls, d: Optional[dict]):
    if d is None:
        return None
    if is_dataclass(d):
        return d
    known = {f.name for f in fields(cls)}
    unknown = set(d) - known
    if unknown:
        raise KeyError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**copy.deepcopy(d))


def from_dict(d: dict) -> RunConfig:
    d = copy.deepcopy(d)
    kwargs = {}
    for k, v in d.items():
        if k in _NESTED:
            kwargs[k] = _build(_NESTED[k], v)
        else:
            kwargs[k] = v
    known = {f.name for f in fields(RunConfig)}
    unknown = set(kwargs) - known
    if unknown:
        raise KeyError(f"unknown RunConfig keys: {sorted(unknown)}")
    return RunConfig(**kwargs)


def apply_overrides(d: dict, overrides: dict) -> dict:
    """Apply {'optics.K': 4, 'compile.lr': 0.1, 'noise': {...}} to a RunConfig dict (returns a copy).

    Setting a key under a section that is None (e.g. 'noise.etch_sigma' when noise is null) creates
    the section from its defaults first.
    """
    out = copy.deepcopy(d)
    for key, value in overrides.items():
        parts = key.split(".")
        node = out
        for i, p in enumerate(parts[:-1]):
            if node.get(p) is None:
                if i == 0 and p in _NESTED:
                    node[p] = to_dict(_NESTED[p]())
                else:
                    node[p] = {}
            node = node[p]
        node[parts[-1]] = copy.deepcopy(value)
    return out


def canonical_json(d: dict) -> str:
    d = copy.deepcopy(d)
    d.pop("notes", None)
    d.pop("name", None)
    return json.dumps(d, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(cfg: Union[RunConfig, dict], length: int = 10) -> str:
    d = to_dict(cfg) if is_dataclass(cfg) else cfg
    return hashlib.sha1(canonical_json(d).encode()).hexdigest()[:length]

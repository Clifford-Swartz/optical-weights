"""Conditional input-bank / readout scheduling, not a hardware performance prediction.

The V4 graph covers the major linear maps in the existing budget. Attention,
compressors, routing scores, Hyper-Connections, norms, activation functions,
accumulation and host transfers remain electronic; their time is an explicit
EXTERNAL budget, not zero-cost hardware. All-to-all optical routing and calibrated
reference collection are assumed. Tile accuracy is NOT established by this model.

Each stage has a conservative barrier: its successor waits for every tile output.
Encoding initiation interval, readout interval and command-to-result latency are
distinct inputs. Broadcast consumes multiple readout banks simultaneously and
only combines jobs carrying the SAME input chunk. No light or detectors are free.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Iterable


@dataclass(frozen=True)
class Stage:
    name: str
    n_in: int
    n_out: int
    copies: int = 1
    shared_input: bool = False

    def __post_init__(self):
        for v in (self.n_in, self.n_out, self.copies):
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ValueError("matrix dimensions and copies must be positive integers")


@dataclass(frozen=True)
class Resources:
    input_width: int = 4096
    output_width: int = 4096
    encoder_banks: int = 1
    readout_banks: int = 1
    broadcast: int = 1
    rails: int = 1
    latency_us: float = 1.0
    encoder_interval_us: float = 1.0
    readout_interval_us: float = 1.0

    def __post_init__(self):
        for v in (self.input_width, self.output_width, self.encoder_banks,
                  self.readout_banks, self.broadcast, self.rails):
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ValueError("resource counts must be positive integers")
        for v in (self.latency_us, self.encoder_interval_us, self.readout_interval_us):
            if not math.isfinite(v) or v <= 0:
                raise ValueError("timings must be finite and positive")
        if self.latency_us < self.readout_interval_us:
            raise ValueError("readout interval cannot exceed latency in this reservation model")

    @property
    def logical_input_width(self):
        return self.input_width // self.rails

    @property
    def arrays12(self):
        return self.encoder_banks * math.ceil(self.input_width / 12)


def v4_stages(cfg: dict, fuse_output: bool = False) -> list[Stage]:
    """Major maps in the existing budget, using official model dimensions.

    Output-factor fusion is exact for ideal adjacent linear maps; compiling its
    larger matrix as accurate optics is a separate, unperformed experiment.
    q/index head maps share qr; expert gate/up maps share x. Expert DOWN inputs
    and the grouped output inputs differ and must not be broadcast together.
    """
    d, layers = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"])
    h = int(cfg["num_attention_heads"]) * int(cfg["head_dim"])
    q, o, g = int(cfg["q_lora_rank"]), int(cfg["o_lora_rank"]), int(cfg["o_groups"])
    kv = int(cfg["head_dim"])
    ix = int(cfg["index_n_heads"]) * int(cfg["index_head_dim"])
    x = int(cfg["moe_intermediate_size"])
    experts = int(cfg["num_experts_per_tok"]) + int(cfg["n_shared_experts"])
    ratios = cfg["compress_ratios"][:layers]
    if len(ratios) != layers or h % g:
        raise ValueError("invalid layer compression list or grouped output")
    out = []
    for l, ratio in enumerate(ratios):
        out += [Stage(f"L{l}/q_latent_kv", d, q + kv),
                Stage(f"L{l}/q_index_heads", q, h + (ix if ratio == 4 else 0))]
        if fuse_output:
            out.append(Stage(f"L{l}/o_fused", h, d))
        else:
            out += [Stage(f"L{l}/o_grouped", h // g, o, g),
                    Stage(f"L{l}/o_second", o * g, d)]
        out += [Stage(f"L{l}/expert_gate_up", d, 2 * x, experts, True),
                Stage(f"L{l}/expert_down", x, d, experts)]
    out.append(Stage("output/logits", d, int(cfg["vocab_size"])))
    return out


def tasks(stage: Stage, r: Resources) -> Iterable[int]:
    """Yield number of simultaneously detected branches in each input launch."""
    width = r.logical_input_width
    if width < 1:
        raise ValueError("not enough physical channels for the requested rails")
    ni, no = math.ceil(stage.n_in / width), math.ceil(stage.n_out / r.output_width)
    fan = min(r.broadcast, r.readout_banks)
    groups = 1 if stage.shared_input else stage.copies
    branches = no * (stage.copies if stage.shared_input else 1)
    for _ in range(groups * ni):
        for start in range(0, branches, fan):
            yield min(fan, branches - start)


def simulate(stages: list[Stage], r: Resources, digital_us: float = 0.0) -> dict:
    """Deterministic reservation schedule with finite encoder AND readout pools.

    Readout reservations occur at latency - readout_interval after launch. A
    bank can encode another independent job before an earlier result arrives.
    digital_us is serialized with the optical graph; no unproven overlap credit.
    """
    if not math.isfinite(digital_us) or digital_us < 0:
        raise ValueError("digital budget must be finite and nonnegative")
    enc = [0.0] * r.encoder_banks
    det = [0.0] * r.readout_banks
    ready, launches, evaluations, enc_busy, det_busy = 0.0, 0, 0, 0.0, 0.0
    rows = []
    offset = r.latency_us - r.readout_interval_us
    for stage in stages:
        begin, end, n_launch, n_eval = ready, ready, 0, 0
        for branches in tasks(stage, r):
            e = heapq.heappop(enc)
            readers = [heapq.heappop(det) for _ in range(branches)]
            start = max(ready, e, max(readers) - offset)
            finish = start + r.latency_us
            heapq.heappush(enc, start + r.encoder_interval_us)
            for _ in readers:
                heapq.heappush(det, finish)
            end = max(end, finish)
            n_launch += 1
            n_eval += branches
            enc_busy += r.encoder_interval_us
            det_busy += branches * r.readout_interval_us
        ready = end
        launches += n_launch
        evaluations += n_eval
        rows.append(dict(name=stage.name, launches=n_launch, tile_evaluations=n_eval,
                         latency_us=end-begin))
    total = ready + digital_us
    return dict(optical_us=ready, digital_us=digital_us, token_us=total,
                tokens_per_second=1e6/total if total else None,
                encoder_launches=launches, tile_evaluations=evaluations,
                arrays12=r.arrays12, physical_emitters=r.encoder_banks*r.input_width,
                detector_channels=r.readout_banks*r.output_width,
                encoder_busy_us=enc_busy, readout_busy_us=det_busy,
                # Includes a final reset that may extend past the last output.
                encoder_horizon_us=max([ready]+enc),
                stages=rows)


def geometry_scale(pitch: float, factor: float, gaps: list[float]) -> dict:
    """Paraxial thin-mask similarity at FIXED wavelength, phase and grid count.

    Transverse dimensions scale by s, gaps by s^2; etch heights do not scale.
    This does not validate high-NA/rigorous optics, new compilation or tolerances.
    """
    if not math.isfinite(factor) or factor <= 0 or pitch <= 0 or any(g < 0 for g in gaps):
        raise ValueError("invalid geometry scaling")
    return dict(pitch=pitch*factor, gaps=[g*factor**2 for g in gaps],
                transverse_factor=factor, gap_factor=factor**2, depth_factor=1.0)


def photon_cost(outputs: int, photons_per_output: float, eta: float,
                route_loss_db: float = 0.0, wavelength: float = 940e-9,
                exposure_us: float = 1.0, branches: int = 1) -> dict:
    """Signal-only energy lower bound; excludes LO, drivers and stabilization.

    eta is SOURCE-to-DETECTED-MODE efficiency before route loss, not plane power.
    Per-output photon count is a mean; actual channel outliers are not modeled.
    """
    if outputs < 1 or branches < 1 or photons_per_output <= 0 or not 0 < eta <= 1:
        raise ValueError("invalid photon accounting")
    if route_loss_db < 0 or exposure_us <= 0 or wavelength <= 0:
        raise ValueError("invalid optical parameters")
    detected_j = outputs * photons_per_output * 6.62607015e-34 * 299792458 / wavelength
    source_j = branches * detected_j / eta * 10**(route_loss_db/10)
    return dict(detected_signal_j_per_branch=detected_j, source_signal_j=source_j,
                source_signal_w=source_j/(exposure_us*1e-6),
                fixed_source_photon_fraction=10**(-route_loss_db/10)/branches)

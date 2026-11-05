"""Measure-and-correct printing (route 1): print plates one at a time, measure each printed plate's depth error,
recompile the plates not yet printed around the measured errors.

Starts from the process-aware small design of scripts/polymer_study.py (4 lambda, 0.4 um blur, 32 levels,
SmolLM2 L15 q_proj block 32x32, P=64, K=3, os=8). For each simulated device (same random draws for both arms):
  * no correction: all plates printed from the design, each with its true depth error
  * measure-and-correct: print plate 1 -> measure (true error + measurement noise) -> fine-tune plates 2..K with
    plate 1's measured error in the forward pass -> print plate 2 -> ... ; the last plate's own error is uncorrectable
The blur of the session is taken as measured after the first print. Scale is recalibrated per device at the end.

    scripts/wsl python scripts/measure_correct.py --tier typical --devices 4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from owc.baselines import baseline_table
from owc.compile import evaluate
from owc.config import MatrixSpec, OpticsConfig
from owc.matrices import load_matrix
from owc.rigorous.plate_model import build_model, relief_height_wl, rigorous_draw
from owc.system import DeviceDraw, OpticalSystem, wrap_quantized
from owc.utils import get_device

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from polymer_study import LEVELS, POLYMER, TIERS  # noqa: E402

DESIGN = Path("runs/_polymer/small_pitch_4_blur_0.4_nt_none.pt")


def draw_units(K, P, gen):
    """The random numbers of one fabricated device (shared by both arms)."""
    return {"eps": torch.rand(K, 1, 1, generator=gen) * 2 - 1, "dose": torch.randn(K, P, P, generator=gen),
            "offs": torch.rand(LEVELS, generator=gen) * 2 - 1, "blur": float(torch.rand(1, generator=gen)) * 2 - 1}


def true_errors(system, errs, u):
    """Per-plate depth-error maps (rad) of the device with random numbers u, for the CURRENT design + blur factor.
    Scale and calibration act on the depth actually printed (design level); dose noise is per pixel."""
    phi = wrap_quantized(system.stack.phases.detach(), LEVELS, 1.0)
    dev = phi.device
    lvl = torch.round(phi / (2 * np.pi / LEVELS)).long() % LEVELS
    maps = (phi * u["eps"].to(dev) * errs["scale"] + (u["offs"].to(dev) * errs["cal"] * 2 * np.pi)[lvl]
            + u["dose"].to(dev) * errs["dose"] * 2 * np.pi)
    return maps, 1 + u["blur"] * errs["blur_var"]


def evaluate_device(system, model, W, Xev, err_maps, blur_px, H):
    base = DeviceDraw(phase_noise=err_maps.to(system.stack.phases.dtype), edge_sigma_px=blur_px)
    cache: dict = {}
    best = 1e9
    for z in np.linspace(0, H, 3):
        d = rigorous_draw(system, model, z_cal_wl=float(z), base=base, cache=cache)
        best = min(best, evaluate(system, W, Xev, draw=d, eta_samples=16, cont=False)["act_err"])
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=list(TIERS), default="typical")
    ap.add_argument("--devices", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100)          # fine-tune steps after each printed plate
    ap.add_argument("--meas", type=float, default=0.005)       # measurement noise, fraction of 2 pi per pixel
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    dev = get_device()
    b = load_matrix(MatrixSpec(source="smollm2", name="q_proj", layer=15, block=[0, 0, 32, 32],
                               n_act_train=4096, n_act_eval=1024), device=dev)
    W, Xtr, Xev = b.W, b.X_train, b.X_eval
    thr = baseline_table(W, X_eval=Xev, X_calib=Xtr)["int4_rtn"]["act"]
    optics = OpticsConfig(P=64, K=3, oversample=8, levels=LEVELS, pitch_wl=4.0)
    blur0 = 0.4e-6 / optics.pitch
    model = build_model(4.0, LEVELS, POLYMER, model="multislice", os=8, log=lambda s: None)
    H = relief_height_wl(LEVELS, POLYMER)
    design = torch.load(DESIGN, map_location=dev)
    errs = TIERS[a.tier]
    t0 = time.time()
    log = lambda s: print(f"[{a.tier}] {s} ({time.time() - t0:.0f} s)", flush=True)
    gen = torch.Generator().manual_seed(a.seed)
    results = []
    for dv in range(a.devices):
        system = OpticalSystem(optics, N=32, M=32, device=dev)
        system.load_state_dict(design, strict=False)
        system.set_quant_beta(1.0)
        units = draw_units(optics.K, optics.P, gen)
        true_maps, blur_f = true_errors(system, errs, units)
        blur = blur0 * blur_f
        plain = evaluate_device(system, model, W, Xev, true_maps, blur, H)

        # measure-and-correct: plates are printed in order; printed plates are frozen with their measured error
        K = optics.K
        known = torch.zeros_like(true_maps)
        printed = torch.zeros(K, dtype=torch.bool)
        g = torch.Generator().manual_seed(1000 + dv)
        for k in range(K):
            # print plate k from the CURRENT (re-optimised) design with the same device random numbers
            cur_maps, _ = true_errors(system, errs, units)
            true_maps[k] = cur_maps[k]
            meas = true_maps[k] + torch.randn(true_maps[k].shape, generator=g).to(dev) * a.meas * 2 * np.pi
            known[k] = meas
            printed[k] = True
            if k == K - 1:
                break
            opt = torch.optim.Adam(list(system.phase_parameters()), lr=0.01)
            cache: dict = {}
            mask = (~printed).to(dev).float()[:, None, None]
            for step in range(a.steps):
                x = Xtr[torch.randint(0, Xtr.shape[0], (64,), generator=g)]
                base = DeviceDraw(phase_noise=known.to(system.stack.phases.dtype), edge_sigma_px=blur)
                y = system(system.lift(x), draw=rigorous_draw(system, model, z_cal_wl=0.0, base=base, cache=cache, ste=True))
                tgt = x @ W.T
                s = ((y * tgt).sum() / (y * y).sum()).detach()
                loss = ((s * y - tgt) ** 2).sum() / (tgt ** 2).sum()
                opt.zero_grad()
                loss.backward()
                system.stack.phases.grad *= mask             # printed plates cannot change
                opt.step()
        corrected = evaluate_device(system, model, W, Xev, true_maps, blur, H)
        results.append({"device": dv, "no_correction": plain, "measure_and_correct": corrected})
        log(f"device {dv}: no correction {plain:.4f} -> measure-and-correct {corrected:.4f} (INT4 {thr:.4f})")
    nc = [r["no_correction"] for r in results]
    mcr = [r["measure_and_correct"] for r in results]
    out = {"tier": a.tier, **errs, "meas_noise": a.meas, "int4_act": thr, "g2_bar": 1.5 * thr, "devices": results,
           "median_no_correction": float(np.median(nc)), "median_corrected": float(np.median(mcr))}
    log(f"MEDIAN no correction {np.median(nc):.4f} -> measure-and-correct {np.median(mcr):.4f} | INT4 {thr:.4f}, "
        f"G2 bar {1.5 * thr:.4f}")
    Path("runs/_polymer").mkdir(parents=True, exist_ok=True)
    Path(f"runs/_polymer/measure_correct_{a.tier}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

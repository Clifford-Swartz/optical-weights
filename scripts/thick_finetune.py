"""Thick-plate-aware fine-tuning: can compiling through the rigorous (multislice) plate model recover the
accuracy that etched relief loses at small pixel pitch (owc/rigorous, plan 8.3)?

Same test system as owc.rigorous.pitch_check (SmolLM2 L15 q_proj block 32x32, P=64, K=3, L=16, 800-step thin
compile). Then fine-tune the plates with every plate replaced by the multislice relief model in the forward
pass (straight-through: rigorous value, thin-element gradient; thick-plate gap correction included), and score
exactly like pitch_check (owc.compile.evaluate with the scale refitted, best calibration plane in [0, H]).

    scripts/wsl python scripts/thick_finetune.py --pitch 4 --steps 300
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from owc.baselines import baseline_table
from owc.compile import compile_matrix, evaluate
from owc.config import CompileConfig, MatrixSpec, OpticsConfig
from owc.matrices import load_matrix
from owc.rigorous.plate_model import build_model, relief_height_wl, rigorous_draw
from owc.utils import get_device


def rigorous_err(system, model, W, Xev, H_wl):
    best = None
    for z in np.linspace(0.0, H_wl, 3):
        d = rigorous_draw(system, model, z_cal_wl=float(z), cache={})
        e = evaluate(system, W, Xev, draw=d, eta_samples=64, cont=False)["act_err"]
        best = e if best is None else min(best, e)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pitch", type=float, required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    dev = get_device()
    torch.manual_seed(0)
    spec = MatrixSpec(source="smollm2", name="q_proj", layer=15, block=[0, 0, 32, 32], n_act_train=4096,
                      n_act_eval=1024)
    b = load_matrix(spec, device=dev)
    W, Xtr, Xev = b.W, b.X_train, b.X_eval
    thr = baseline_table(W, X_eval=Xev, X_calib=Xtr)["int4_rtn"]["act"]
    optics = OpticsConfig(P=64, K=3, oversample=2, levels=16, pitch_wl=a.pitch)
    t0 = time.time()
    res = compile_matrix(W, optics, CompileConfig(objective="activation", steps=800, prune=False, eval_every=800),
                         X_train=Xtr, X_eval=Xev, device=dev, log=None)
    system = res.system
    model = build_model(a.pitch, 16, "fused_silica", model="multislice", os=optics.oversample, log=lambda s: None)
    H_wl = relief_height_wl(16, "fused_silica")
    out = {"pitch_wl": a.pitch, "int4_act": thr, "thin_err_scalar": res.metrics["act_err"]}
    out["thin_err_rigorous"] = rigorous_err(system, model, W, Xev, H_wl)
    print(f"[{a.pitch}λ] thin compile: scalar {out['thin_err_scalar']:.4f}, real glass {out['thin_err_rigorous']:.4f}, "
          f"INT4 {thr:.4f} ({time.time() - t0:.0f} s)", flush=True)

    system.set_quant_beta(1.0)
    params = list(system.phase_parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    cache: dict = {}
    g = torch.Generator(device="cpu").manual_seed(1)
    curve = []
    for step in range(1, a.steps + 1):
        idx = torch.randint(0, Xtr.shape[0], (a.batch,), generator=g)
        x = Xtr[idx]
        draw = rigorous_draw(system, model, z_cal_wl=0.0, cache=cache, ste=True)
        y = system(system.lift(x), draw=draw)
        tgt = x @ W.T
        s = ((y * tgt).sum() / (y * y).sum()).detach()
        loss = ((s * y - tgt) ** 2).sum() / (tgt ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == a.steps:
            e = rigorous_err(system, model, W, Xev, H_wl)
            curve.append((step, e))
            print(f"[{a.pitch}λ] step {step}: loss {loss.item():.4f}, real-glass act_err {e:.4f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    out["thick_aware_err_rigorous"] = min(e for _, e in curve)
    out["thick_aware_final"] = curve[-1][1]
    out["curve"] = curve
    out["seconds"] = time.time() - t0
    out["passes_g1"] = out["thick_aware_final"] <= thr
    p = Path("runs/_thick")
    p.mkdir(parents=True, exist_ok=True)
    (p / f"pitch_{a.pitch:g}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "curve"}), flush=True)


if __name__ == "__main__":
    main()

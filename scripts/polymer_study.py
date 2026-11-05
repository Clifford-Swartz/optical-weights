"""Route 1 fabrication study: greyscale DMD projection lithography into an optical polymer.

Physics per plate: polymer relief (n = 1.51) on a fused-silica substrate, 32 depth levels from greyscale dose,
thick-relief propagation (multislice, owc.rigorous), projection/resist blur of the depth map, and random process
errors per fabricated device:
  * dose      per-pixel dose noise           -> depth noise, sigma as a fraction of the full 2 pi depth
  * scale     per-plate exposure / shrinkage -> depth scale (1 + eps), eps ~ U(-a, a)
  * blur_var  blur variation flash to flash  -> edge sigma (1 + U(-b, b))
  * cal       dose->depth calibration residual -> per-level offsets U(-c, c) (fraction of 2 pi)

Sizes:
  small  SmolLM2 L15 q_proj block 32x32, P=64, K=3, thin compile from scratch (same system as the pitch check)
  g1     the full 576x576 q_proj, P=576, K=4, starting from the G1 design-point plates (runs/capacity_smollm_q/24e9d8efd1)

Steps: score the starting plates on the real process; process-aware fine-tune (forward = thick polymer relief +
blur [+ random process errors with --noise-train]); Monte Carlo over fabricated devices at two process tiers
(scale recalibrated per device); optional --sens one-error-at-a-time budget.
At g1 size the thick-relief correction is refreshed every --refresh steps (frozen in between; value
exp(i phi) + [t_ms(phi_old) - exp(i phi_old)], thin-element gradient). Evaluations always use the exact model.

    scripts/wsl python scripts/polymer_study.py --size small --pitch 4 --sens
    scripts/wsl python scripts/polymer_study.py --size small --pitch 4 --noise-train typical
    scripts/wsl python scripts/polymer_study.py --size g1 --pitch 4 --refresh 25 --draws 6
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
from owc.rigorous.rcwa import Material
from owc.system import DeviceDraw, OpticalSystem, wrap_quantized
from owc.utils import get_device

LEVELS = 32
POLYMER = Material("polymer_on_silica", 1.51 + 0j, 1.4507 + 0j)
TIERS = {
    "good": dict(dose=0.01, scale=0.01, blur_var=0.10, cal=0.005),
    "typical": dict(dose=0.03, scale=0.02, blur_var=0.25, cal=0.01),
}
G1_RUN = Path("runs/capacity_smollm_q/24e9d8efd1")


def device_draw(system, blur_px, errs, gen):
    """DeviceDraw for one fabricated device; errs=None -> nominal process (blur only)."""
    st = system.stack
    K, P = st.phases.shape[0], st.phases.shape[1]
    dev = st.phases.device
    phi = wrap_quantized(st.phases.detach(), LEVELS, 1.0)
    noise, level_off, blur = torch.zeros_like(phi), None, blur_px
    if errs is not None:
        eps = (torch.rand(K, 1, 1, generator=gen) * 2 - 1).to(dev) * errs.get("scale", 0.0)
        noise = phi * eps + torch.randn(K, P, P, generator=gen).to(dev) * errs.get("dose", 0.0) * 2 * np.pi
        if errs.get("cal", 0.0) > 0:
            level_off = (torch.rand(LEVELS, generator=gen) * 2 - 1).to(torch.float64) * errs["cal"] * 2 * np.pi
        blur = blur_px * (1 + (float(torch.rand(1, generator=gen)) * 2 - 1) * errs.get("blur_var", 0.0))
    return DeviceDraw(phase_noise=noise.to(phi.dtype), level_offsets=level_off, edge_sigma_px=blur)


def score(system, model, W, Xev, base, z, cache=None):
    d = rigorous_draw(system, model, z_cal_wl=z, base=base, cache={} if cache is None else cache)
    return evaluate(system, W, Xev, draw=d, eta_samples=32, cont=False)["act_err"]


def best_z(system, model, W, Xev, base, H):
    cache: dict = {}
    return min((score(system, model, W, Xev, base, float(z), cache), float(z)) for z in np.linspace(0, H, 3))


def mc(system, model, W, Xev, blur_px, errs, z, draws, seed=100):
    gen = torch.Generator().manual_seed(seed)
    e = [score(system, model, W, Xev, device_draw(system, blur_px, errs, gen), z) for _ in range(draws)]
    return {"median": float(np.median(e)), "p95": float(np.percentile(e, 95)), "all": [float(v) for v in e]}


class FrozenThick:
    """plate_fn with the thick-relief correction refreshed every `every` calls per plate."""

    def __init__(self, model, every):
        self.model, self.every, self.delta, self.age = model, every, {}, {}

    def __call__(self, k, phi):
        thin = torch.polar(torch.ones_like(phi), phi)
        if k not in self.delta or self.age[k] >= self.every:
            with torch.no_grad():
                self.delta[k] = self.model.apply(phi.detach()).to(thin.dtype) - thin.detach()
            self.age[k] = 0
        self.age[k] += 1
        return thin + self.delta[k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=["small", "g1"], default="small")
    ap.add_argument("--pitch", type=float, default=4.0)
    ap.add_argument("--blur-um", type=float, default=0.4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--os", type=int, default=None)
    ap.add_argument("--noise-train", choices=["none", "good", "typical"], default="none")
    ap.add_argument("--sens", action="store_true")
    ap.add_argument("--refresh", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.01)
    a = ap.parse_args()
    dev = get_device()
    torch.manual_seed(0)
    g1 = a.size == "g1"
    os_ = a.os or (4 if g1 else 8)
    spec = (MatrixSpec(source="smollm2", name="q_proj", layer=15, n_act_train=8192, n_act_eval=2048) if g1 else
            MatrixSpec(source="smollm2", name="q_proj", layer=15, block=[0, 0, 32, 32], n_act_train=4096, n_act_eval=1024))
    b = load_matrix(spec, device=dev)
    W, Xtr, Xev = b.W, b.X_train, b.X_eval
    thr = baseline_table(W, X_eval=Xev, X_calib=Xtr)["int4_rtn"]["act"]
    optics = OpticsConfig(P=576 if g1 else 64, K=4 if g1 else 3, oversample=os_, levels=LEVELS, pitch_wl=a.pitch)
    blur_px = a.blur_um * 1e-6 / optics.pitch
    tag = f"[{a.size} {a.pitch:g}λ blur {a.blur_um} nt={a.noise_train}]"
    t0 = time.time()
    log = lambda s: print(f"{tag} {s} ({time.time() - t0:.0f} s)", flush=True)
    if g1:
        system = OpticalSystem(optics, N=W.shape[1], M=W.shape[0], device=dev)
        with torch.no_grad():
            system.stack.phases.copy_(torch.from_numpy(np.load(G1_RUN / "phases.npy")).to(dev))
        start = "G1 design-point plates"
    else:
        res = compile_matrix(W, optics, CompileConfig(objective="activation", steps=800, prune=False, eval_every=800),
                             X_train=Xtr, X_eval=Xev, device=dev, log=None)
        system, start = res.system, "thin compile"
    system.set_quant_beta(1.0)
    model = build_model(a.pitch, LEVELS, POLYMER, model="multislice", os=os_, log=lambda s: None)
    H = relief_height_wl(LEVELS, POLYMER)
    out = {"size": a.size, "pitch_wl": a.pitch, "blur_um": a.blur_um, "blur_frac_pitch": blur_px, "int4_act": thr,
           "noise_train": a.noise_train, "oversample": os_}
    out["start_scalar"] = evaluate(system, W, Xev, eta_samples=32, cont=False)["act_err"]
    out["start_on_process"], _ = best_z(system, model, W, Xev, device_draw(system, blur_px, None, None), H)
    log(f"INT4 {thr:.4f} | {start}: scalar {out['start_scalar']:.4f}, made in polymer {out['start_on_process']:.4f}")

    # process-aware fine-tune
    opt = torch.optim.Adam(list(system.phase_parameters()), lr=a.lr)
    g = torch.Generator().manual_seed(1)
    gn = torch.Generator().manual_seed(2)
    errs_train = None if a.noise_train == "none" else TIERS[a.noise_train]
    frozen = FrozenThick(model, a.refresh) if a.refresh > 1 else None
    gap_scale = rigorous_draw(system, model, z_cal_wl=0.0, base=DeviceDraw()).gap_scale
    cache: dict = {}
    bs = 16 if g1 else 64
    for step in range(1, a.steps + 1):
        x = Xtr[torch.randint(0, Xtr.shape[0], (bs,), generator=g)]
        base = device_draw(system, blur_px, errs_train, gn)
        if frozen is not None:
            draw = DeviceDraw(phase_noise=base.phase_noise, level_offsets=base.level_offsets,
                              edge_sigma_px=base.edge_sigma_px, gap_scale=gap_scale, plate_fn=frozen)
        else:
            draw = rigorous_draw(system, model, z_cal_wl=0.0, base=base, cache=cache, ste=True)
        y = system(system.lift(x), draw=draw)
        tgt = x @ W.T
        s = ((y * tgt).sum() / (y * y).sum()).detach()
        loss = ((s * y - tgt) ** 2).sum() / (tgt ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            log(f"step {step}: loss {loss.item():.4f}")
    out["aware_nominal"], z = best_z(system, model, W, Xev, device_draw(system, blur_px, None, None), H)
    out["z_cal_wl"] = z
    log(f"process-aware plates, nominal process: {out['aware_nominal']:.4f}")
    for tier, errs in TIERS.items():
        out[f"mc_{tier}"] = {**mc(system, model, W, Xev, blur_px, errs, z, a.draws), **errs}
        m = out[f"mc_{tier}"]
        log(f"{tier} fab {errs}: median {m['median']:.4f}, p95 {m['p95']:.4f} | INT4 {thr:.4f}, G2 bar {1.5 * thr:.4f}")
    if a.sens:
        out["sens"] = {}
        for k, v in TIERS["typical"].items():
            out["sens"][k] = mc(system, model, W, Xev, blur_px, {k: v}, z, a.draws)
            log(f"typical {k}={v} alone: median {out['sens'][k]['median']:.4f}")
        for k, v in TIERS["typical"].items():
            out["sens"][k + "_x0.5"] = mc(system, model, W, Xev, blur_px, {k: v / 2}, z, a.draws)
            log(f"half-typical {k}={v / 2} alone: median {out['sens'][k + '_x0.5']['median']:.4f}")
    out["seconds"] = time.time() - t0
    p = Path("runs/_polymer")
    p.mkdir(parents=True, exist_ok=True)
    name = f"{a.size}_pitch_{a.pitch:g}_blur_{a.blur_um:g}_nt_{a.noise_train}.json"
    (p / name).write_text(json.dumps(out, indent=1))
    torch.save(system.state_dict(), p / name.replace(".json", ".pt"))
    log("saved " + str(p / name))


if __name__ == "__main__":
    main()

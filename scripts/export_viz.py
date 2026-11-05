"""Compile a small demo system and export everything the browser simulator (viz/) needs.

The browser re-implements the forward physics (band-limited angular spectrum, encoder, plates, homodyne
detector) in JavaScript and checks itself against the effective matrix exported here.

    scripts/wsl python scripts/export_viz.py
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
from PIL import Image

from owc.baselines import baseline_table
from owc.compile import compile_matrix
from owc.config import CompileConfig, MatrixSpec, OpticsConfig
from owc.matrices import load_matrix
from owc.utils import get_device

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "viz" / "demo_data.json"
G1_RUN = REPO / "runs" / "capacity_smollm_q" / "24e9d8efd1"


def png_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    dev = get_device()
    torch.manual_seed(0)
    spec = MatrixSpec(source="smollm2", name="q_proj", layer=15, block=[0, 0, 16, 16])
    b = load_matrix(spec, device=dev)
    W, Xtr, Xev = b.W, b.X_train, b.X_eval

    optics = OpticsConfig(P=32, K=3, oversample=4, pad_factor=2, levels=16, pitch_wl=4.0, d_rel=1.0,
                          in_fill=0.5, out_fill=0.5)
    ccfg = CompileConfig(objective="activation", steps=1500, batch=64, lr=0.05, eval_every=500, prune=False,
                         init="random", seed=0)
    res = compile_matrix(W, optics, ccfg, X_train=Xtr, X_eval=Xev, device=dev, log=print)
    sysm = res.system
    base = baseline_table(W, X_eval=Xev, X_calib=Xtr)

    levels = sysm.quantized_levels()[0].cpu().numpy().astype(int)          # (K, P, P)
    C = res.C_opt.detach().cpu().numpy()
    scale = float(res.scale) if not torch.is_tensor(res.scale) else float(res.scale.mean())
    enc, det = sysm.encoder, sysm.detector
    rects = lambda rs: [[r.r0, r.c0, r.h, r.w] for r in rs]

    # sample inputs: held-out activation rows, normalised by the global RMS so sliders behave
    X = Xev[:64].cpu().numpy()
    g1 = json.loads((G1_RUN / "metrics.json").read_text())
    hist = pd.read_parquet(G1_RUN / "history.parquet")
    cols = [c for c in ("step", "stage", "act_err", "matrix_err", "act_err_cont", "beta") if c in hist.columns]
    hist = hist[cols].replace({np.nan: None})

    g1_levels = np.load(G1_RUN / "levels.npy")                               # (K, 576, 576)
    tw = matplotlib.colormaps["twilight"]
    g1_pngs = []
    for k in range(g1_levels.shape[0]):
        lv = g1_levels[k].astype(np.float64) / 16.0
        rgb = (tw(lv)[..., :3] * 255).astype(np.uint8)
        g1_pngs.append(png_b64(rgb))

    data = {
        "optics": {"wavelength": optics.wavelength, "pitch": optics.pitch, "P": optics.P, "K": optics.K,
                    "oversample": optics.oversample, "pad_factor": optics.pad_factor, "n": optics.n,
                    "dx": optics.dx, "plate_offset": optics.plate_offset, "gaps": optics.gaps(),
                    "d_unit": optics.d_unit, "levels": optics.levels, "band_limit": optics.band_limit},
        "N": int(W.shape[1]), "M": int(W.shape[0]),
        "enc_rects": rects(enc.rects), "det_rects": rects(det.rects),
        "levels": levels.tolist(),
        "W": W.cpu().numpy().tolist(),
        "C_re": C.real.tolist(), "C_im": C.imag.tolist(),
        "scale": scale,
        "X": X.tolist(),
        "metrics": {k: res.metrics.get(k) for k in ("act_err", "matrix_err", "eta", "eta_signal", "eta_plane",
                                                     "imag_frac", "free_phases_per_weight")},
        "baseline": {"int4_act": base["int4_rtn"]["act"], "int4_fro": base["int4_rtn"]["fro"],
                     "gptq4_act": base["gptq4"]["act"], "int3_act": base["int3_rtn"]["act"]},
        "g1": {"metrics": {k: g1.get(k) for k in ("act_err", "matrix_err", "eta", "free_phases_per_weight",
                                                  "compile_seconds", "act_err_stage1", "act_err_transfer")},
               "baselines": {"int4_act": g1["baselines"]["int4_rtn"]["act"],
                             "gptq4_act": g1["baselines"]["gptq4"]["act"],
                             "int3_act": g1["baselines"]["int3_rtn"]["act"],
                             "int4_fro": g1["baselines"]["int4_rtn"]["fro"]} if "baselines" in g1 else None,
               "history": hist.to_dict(orient="list"), "plates": g1_pngs},
    }
    rig = REPO / "reports" / "rigorous_pitch.json"
    if rig.exists():
        data["rigorous"] = json.loads(rig.read_text())
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data))
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB", "demo act_err", res.metrics.get("act_err"),
          "int4", base["int4_rtn"]["act"])


if __name__ == "__main__":
    main()

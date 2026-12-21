"""Frozen-device spectral and angular acceptance under same-source homodyne readout.

Each wavelength/direction is a mutually incoherent illumination component.
For EACH component, propagate the encoded field and correlate it with its own
reference field. Only then sum detector cross responses with power weights.
Never interfere independent wavelengths/directions with one another.

Two explicit reference geometries:
 fixed: on-axis plane reference, on-axis carrier path matched.
 cotilt: reference has the same transverse angle and free-space bulk angular
         phase as an unobstructed path equal to the sum of signal gaps.
The latter is an ideal, specified reference transfer, NOT a constructed relay.

Existing scalar thin-plate model; nondispersive relief, no retraining/fab noise.
Acceptance of this frozen design is not a limit on a broadband-trained design.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .system import DeviceDraw
from .transfer import load_run


def mix_cross_responses(responses, weights):
    """Power-weighted sum of already formed signal/reference cross products."""
    weights=np.asarray(weights,dtype=float)
    if weights.ndim != 1 or len(weights) != len(responses) or np.any(weights<0) or not np.isfinite(weights).all() or weights.sum()<=0:
        raise ValueError("weights must be finite nonnegative and have positive sum")
    weights=weights/weights.sum()
    return sum(float(w)*r for w,r in zip(weights,responses))


def trapezoid_weights(nodes):
    nodes=np.asarray(nodes,dtype=float)
    if len(nodes)<2 or np.any(np.diff(nodes)<=0):
        raise ValueError("at least two strictly increasing nodes required")
    weights=np.zeros(len(nodes))
    delta=np.diff(nodes)/2
    weights[:-1]+=delta
    weights[1:]+=delta
    return weights/weights.sum()


def phase_ramp(n, dx, wavelength, sx, sy, device, dtype):
    if sx*sx+sy*sy>=1:
        raise ValueError("direction must be propagating")
    coord=(torch.arange(n,device=device,dtype=torch.float64)-(n-1)/2)*dx
    arg=2*math.pi/wavelength*(sy*coord[:,None]+sx*coord[None,:])
    return torch.polar(torch.ones_like(arg),arg).to(dtype)


@torch.no_grad()
def cross_response(system, inputs, wavelength, sx=0.0, sy=0.0, chunk=2):
    """Cross response for fixed and co-tilted references, plus signal region power.

    A reference has unit energy in each detector region. Pixel energy in that
    region (including unmatched signal modes) is retained separately.
    """
    cfg=system.cfg
    dev=system.stack.phases.device
    prep=system.stack.prepare(DeviceDraw(wavelength=float(wavelength)))
    n=cfg.n
    Ps=cfg.plate_samples
    off=cfg.plate_offset
    # The cropped input and detector-region coordinates share the full-grid origin.
    ramp_in=phase_ramp(Ps,cfg.dx,wavelength,sx,sy,dev,system.stack.cdtype)
    det=system.detector
    index=det.region_index
    row=torch.div(index,n,rounding_mode="floor").double()
    col=torch.remainder(index,n).double()
    arg=2*math.pi/wavelength*cfg.dx*(sx*(col-(n-1)/2)+sy*(row-(n-1)/2))
    ramp_det=torch.polar(torch.ones_like(arg),-arg).to(system.stack.cdtype).reshape(det.M,det.S)
    # Propagator removes exp(ik*d). Reference tilt adds exp(ik*(cos(theta)-1)*D).
    delta_cos=-(sx*sx+sy*sy)/(1+math.sqrt(1-sx*sx-sy*sy))
    phase=-2*math.pi/wavelength*sum(prep.gaps)*delta_cos
    ref_bulk=complex(math.cos(phase),math.sin(phase))
    out_fixed=[]
    out_tilt=[]
    region_energy=0.0
    for start in range(0,len(inputs),chunk):
        z=inputs[start:start+chunk].to(device=dev,dtype=system.stack.rdtype)
        u,box=system.encoder.forward_box(z)
        field=system.stack.apply(u*ramp_in,prep,box)
        samples=field.flatten(-2).index_select(-1,index).reshape(len(z),det.M,det.S)
        fixed=(samples*det.region_weight).sum(-1)
        tilt=(samples*det.region_weight*ramp_det).sum(-1)*ref_bulk
        region_energy+=float((samples.abs().square()*det.region_valid).sum())
        out_fixed.append(fixed.cpu().numpy())
        out_tilt.append(tilt.cpu().numpy())
        del z,u,field,samples,fixed,tilt
    input_energy=float(inputs.double().square().sum())
    return dict(fixed=np.concatenate(out_fixed),cotilt=np.concatenate(out_tilt),
                eta_region=region_energy/input_energy)


def score(cross, targets, input_energy, fixed_gain, n_cal):
    y=cross.real.astype(np.float64)
    gain=float(np.sum(y[:n_cal]*targets[:n_cal])/np.sum(y[:n_cal]**2))
    val=slice(n_cal,None)
    norm=float(np.sum(targets[val]**2))
    return dict(error=float(np.linalg.norm(gain*y[val]-targets[val])/math.sqrt(norm)),
                fixed_gain_error=float(np.linalg.norm(fixed_gain*y[val]-targets[val])/math.sqrt(norm)),
                gain=gain,eta_signal=float(np.sum(y[val]**2))/input_energy,
                output_energy_ratio=float(np.sum((gain*y[val])**2))/norm)


def run(args):
    started=time.time()
    root=Path(".")
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    h=load_run(args.run,device=args.device,with_matrix=False)
    if h.cfg.arch!="A" or h.cfg.optics.encoding!="signed" or h.cfg.tile:
        raise ValueError("supports untiled architecture A with signed encoding")
    system=h.system.eval()
    torch.set_num_threads(2)
    meta=h.metrics["matrix_meta"]
    xp=root/meta["act"]["eval_cache"]
    wp=root/"data"/"matrices"/meta["source"]/f"L{meta['layer']}_{meta['name']}.pt"
    xall=torch.load(xp,map_location="cpu",weights_only=False)["X"]
    blob=torch.load(wp,map_location="cpu",weights_only=False)
    W=(blob["W"] if isinstance(blob,dict) else blob).double()
    if args.samples%2 or not 4<=args.samples<=len(xall):
        raise ValueError("samples must be even, >=4 and <= cached sample count")
    indices=torch.randperm(len(xall),generator=torch.Generator().manual_seed(args.seed))[:args.samples]
    X=xall[indices].contiguous()
    targets=(X.double()@W.T).numpy()
    ncal=args.samples//2
    input_energy=float(X[ncal:].double().square().sum())
    from .baselines import quantize_rtn
    W4=quantize_rtn(W.float(),4,group_size=128).double()
    T4=(X.double()@W4.T).numpy()
    target_error=float(np.linalg.norm(T4[ncal:]-targets[ncal:])/np.linalg.norm(targets[ncal:]))
    c0=np.load(Path(args.run)/"C_opt.npy")
    expected=(X.double().numpy()@c0.astype(np.complex128).T)
    fixed_gain=float(np.sum(expected[:ncal].real*targets[:ncal])/np.sum(expected[:ncal].real**2))
    paths=[Path(args.run)/"system.pt",Path(args.run)/"config.yaml",Path(args.run)/"C_opt.npy",xp,wp]
    fingerprints={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    signature=hashlib.sha256(json.dumps(dict(inputs=fingerprints,seed=args.seed,samples=args.samples,
                     model=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()[:16]
    cache=Path("runs/_source_acceptance")/signature
    cache.mkdir(parents=True,exist_ok=True)
    wl0=h.cfg.optics.wavelength
    records=[]
    responses={}
    def evaluate(offset_nm=0.0,sx=0.0,sy=0.0):
        key=(float(offset_nm),float(sx),float(sy))
        if key in responses:
            return responses[key]
        name=hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        path=cache/(name+".npz")
        if path.exists():
            with np.load(path) as data:
                r={k:data[k].copy() for k in data.files}
            r["eta_region"]=float(r["eta_region"])
        else:
            r=cross_response(system,X,wl0+offset_nm*1e-9,sx,sy,args.chunk)
            np.savez_compressed(path,**r)
        responses[key]=r
        rec=dict(offset_nm=offset_nm,sx=sx,sy=sy,eta_region=r["eta_region"],
                 fixed=score(r["fixed"],targets,input_energy,fixed_gain,ncal),
                 cotilt=score(r["cotilt"],targets,input_energy,fixed_gain,ncal))
        records.append(rec)
        print(f"{time.time()-started:.1f}s wl offset {offset_nm:+g} nm, angle ({sx*1e3:+g},{sy*1e3:+g}) mrad: "
              f"fixed {rec['fixed']['error']:.5f}, cotilt {rec['cotilt']['error']:.5f}, INT4 {target_error:.5f}",flush=True)
        return r

    center=evaluate()
    discrepancy=float(np.linalg.norm(center["fixed"]-expected)/np.linalg.norm(expected))
    if discrepancy>5e-5:
        raise RuntimeError(f"center does not reproduce saved matrix: {discrepancy}")
    probe=args.stage=="probe"
    offsets=[-10,-1,-0.1,0.1,1,10] if probe else [
        -50,-20,-10,-5,-3,-2,-1,-0.5,-0.25,-0.1,0.1,0.25,0.5,1,2,3,5,10,20,50]
    for offset in offsets:
        evaluate(offset)
    radii_mrad=[0.01,0.1,1,4.65] if probe else [0.003,0.01,0.03,0.1,0.3,1,3,4.65]
    azimuths=2 if probe else args.azimuths
    rings={}
    for radius in radii_mrad:
        group=[]
        for j in range(azimuths):
            phi=2*math.pi*j/azimuths if not probe else math.pi*j/2
            group.append(evaluate(sx=radius*1e-3*math.cos(phi),sy=radius*1e-3*math.sin(phi)))
        rings[radius]=group
    spectral=[]
    disk=[]
    if not probe:
        for halfwidth in [0.1,0.25,0.5,1,2,3,5,10,20,50]:
            nodes=sorted(k[0] for k in responses if k[1:]==(0.0,0.0) and abs(k[0])<=halfwidth)
            weights=trapezoid_weights(nodes)
            row=dict(bandwidth_nm=2*halfwidth,nodes_nm=nodes,weights=weights.tolist())
            for ref in ("fixed","cotilt"):
                mixed=mix_cross_responses([evaluate(t)[ref] for t in nodes],weights)
                row[ref]=score(mixed,targets,input_energy,fixed_gain,ncal)
            # Example residual OPD, after phase calibration at central wavelength.
            phases=[np.exp(2j*math.pi*100e-6*(1/(wl0+t*1e-9)-1/wl0)) for t in nodes]
            mixed=mix_cross_responses([evaluate(t)["fixed"]*p for t,p in zip(nodes,phases)],weights)
            row["fixed_opd_100um"]=score(mixed,targets,input_energy,fixed_gain,ncal)
            row["eta_region"]=float(sum(w*evaluate(t)["eta_region"] for w,t in zip(weights,nodes)))
            spectral.append(row)
        for radius in radii_mrad:
            nodes=[0.0]+[r for r in radii_mrad if r<=radius]
            # Uniform source disk -> integrate radius^2, average over azimuth.
            weights=trapezoid_weights(np.array(nodes)**2)
            row=dict(radius_mrad=radius,radial_nodes_mrad=nodes,radial_weights=weights.tolist())
            for ref in ("fixed","cotilt"):
                ring_means=[center[ref]]+[mix_cross_responses([r[ref] for r in rings[rad]],np.ones(azimuths)) for rad in nodes[1:]]
                row[ref]=score(mix_cross_responses(ring_means,weights),targets,input_energy,fixed_gain,ncal)
            disk.append(row)

    result=dict(schema=1,stage=args.stage,run_dir=args.run,seed=args.seed,samples=args.samples,
                n_calibration=ncal,n_validation=args.samples-ncal,validation_indices=indices[ncal:].tolist(),
                int4_rtn_validation_error=target_error,saved_matrix_reproduction_relative_error=discrepancy,
                wavelength_m=wl0,oversample=system.cfg.oversample,azimuths=azimuths,
                records=records,spectral_bands=spectral,angular_disks=disk,sha256=fingerprints,
                cache_dir=str(cache),elapsed_s=time.time()-started,
                limitations=["Frozen scalar thin-plate model, nondispersive relief.",
                             "No fabrication, detector, photon, solar tracking or weather noise.",
                             "Flat spectral power and uniform centered angular disks.",
                             "Power-weighted homodyne cross responses, not coherent sums of independent source fields.",
                             "Matched on-axis carrier paths; co-tilted reference geometry is ideal and must be constructed.",
                             "Global gain fitted on calibration half, evaluated on separate held-out half.",
                             "Spectral and angular integrals use sampled trapezoid quadrature; convergence must be checked near the boundary.",
                             "Spectral and angular tolerances measured separately; their Cartesian product is NOT validated.",
                             "Only existing 940 nm design assessed; broadband retraining could change tolerances."])
    (out/(args.stage+".json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (out/(args.stage+"_points.csv")).open("w",newline="") as f:
        flat=[dict(offset_nm=r["offset_nm"],sx=r["sx"],sy=r["sy"],
                   fixed_error=r["fixed"]["error"],cotilt_error=r["cotilt"]["error"],
                   eta_region=r["eta_region"]) for r in records]
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    if not probe:
        make_report(out,result)
    print("Saved",out/(args.stage+".json"),flush=True)


def make_report(out,result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    threshold=result["int4_rtn_validation_error"]
    bands=result["spectral_bands"]
    disks=result["angular_disks"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ref in ("fixed","cotilt"):
        axes[0].semilogx([r["bandwidth_nm"] for r in bands],[r[ref]["error"] for r in bands],"o-",label=ref)
        axes[1].semilogx([r["radius_mrad"] for r in disks],[r[ref]["error"] for r in disks],"o-",label=ref)
    axes[0].semilogx([r["bandwidth_nm"] for r in bands],[r["fixed_opd_100um"]["error"] for r in bands],"o--",label="100 um residual OPD")
    axes[0].set(xlabel="Full spectral bandwidth (nm)",ylabel="Held-out relative activation error",title="On-axis spectral mixture")
    axes[1].set(xlabel="Source cone half-angle at encoder (mrad)",ylabel="Held-out relative activation error",title="Monochromatic angular disk mixture")
    for ax in axes:
        ax.axhline(threshold,color="black",linestyle=":",label="INT4-RTN on same vectors")
        ax.grid(True,alpha=.2);ax.legend(fontsize=7)
    fig.suptitle("Frozen 940 nm optical design: acceptance screening")
    fig.tight_layout();fig.savefig(out/"acceptance.png",dpi=170);plt.close(fig)
    lines=["# Source acceptance screening","",
           f"Run: `{result['run_dir']}`. Full saved 576 x 576 device, oversample {result['oversample']}.",
           f"{result['n_calibration']} calibration vectors and {result['n_validation']} held-out validation vectors. No plate retraining.",
           f"INT4-RTN error on the same validation vectors: {threshold:.6f}.",
           f"Zero-offset field propagation agrees with saved complex matrix to relative {result['saved_matrix_reproduction_relative_error']:.3g}.",
           "", "## Interpretation","",
           "Each independent source wavelength/direction is propagated separately. Its own signal/reference interference is formed before averaging detector responses.",
           "Fixed reference is on-axis. Co-tilted reference is an ideal matched angular reference; its implementability and radiometric throughput are not established.",
           "Global gain is recalibrated once for each source distribution on calibration vectors, then tested on separate validation vectors.",
           "These are deterministic error floors. Passing leaves limited room for photon/detector/fabrication noise.",
           "", "## Spectral acceptance (on-axis, centered at 940 nm)","",
           "| Full band | Matched paths error | 100 um residual OPD error | Below INT4, matched |",
           "|---|---:|---:|---|"]
    for row in bands:
        lines.append(f"| {row['bandwidth_nm']:g} nm | {row['fixed']['error']:.6f} | {row['fixed_opd_100um']['error']:.6f} | {row['fixed']['error']<=threshold} |")
    lines+=["","## Angular acceptance (940 nm, uniform source disk)","",
            "| Cone half-angle | Fixed reference error | Co-tilted reference error | Below INT4, co-tilted |",
            "|---|---:|---:|---|"]
    for row in disks:
        lines.append(f"| {row['radius_mrad']:g} mrad | {row['fixed']['error']:.6f} | {row['cotilt']['error']:.6f} | {row['cotilt']['error']<=threshold} |")
    lines+=["","![Acceptance curves](acceptance.png)","","## Limits and next checks",""]
    lines += ["- "+line for line in result["limitations"]]
    lines+=["","Point responses and integration nodes/weights are saved in sweep.json; point data also in sweep_points.csv.",
            "Cached complex detector cross responses are in "+result["cache_dir"]+".",
            "A detected spectral or angular boundary is a sampled bracket, not a certified tolerance.",
            "Use more input vectors and denser quadrature to confirm any candidate before recalculating source power.",
            "", "Reference: [sunlight interferometry experiment](https://imaging.cs.cmu.edu/sunlight_interferometry/).",
            "Alternative incoherent architectures exist, but these results retain the project's signed-field/homodyne architecture.",
            "[Incoherent intensity transformation research](https://www.nature.com/articles/s41377-023-01234-y).",""]
    (out/"README.md").write_text("\n".join(lines))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",default="runs/capacity_smollm_q/24e9d8efd1")
    p.add_argument("--output",default="reports/source_acceptance")
    p.add_argument("--stage",choices=["probe","sweep"],default="probe")
    p.add_argument("--samples",type=int,default=128)
    p.add_argument("--seed",type=int,default=724)
    p.add_argument("--azimuths",type=int,default=8)
    p.add_argument("--chunk",type=int,default=2)
    p.add_argument("--device",default="cuda")
    args=p.parse_args()
    if args.chunk<1 or args.azimuths<4:
        p.error("chunk >= 1 and azimuths >= 4 required")
    run(args)


if __name__=="__main__":
    main()

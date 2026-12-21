"""Photon-counting budget for the explicit shared-sunlight/reference architecture.

Counts BOTH signal photons and reference photons, including unmatched signal
photons in a bucket detector. The same proper complex Gaussian thermal source
feeds both arms. Its reference is projected onto a uniform aperture mode.

At one frequency, define S_m=E|a|^2 (signal mode), S_b=signal bucket energy,
f=E|alpha|^2 (reference projection), q=E[a alpha*].
For one temporal mode, balanced count difference has:
 mean = 2 Re(q), shot variance = S_b + f,
 excess thermal variance = 2*(S_m*f + Re(q^2)).
Arm splitting, transmission, detector QE and reference division across M outputs
are included explicitly below. Independent frequencies add COUNT STATISTICS.

Absolute input encoding uses a passive signed-amplitude mask under a uniform
square beam: kappa_x^2 = N_samples * max_p |encoder(x)[p]|^2.
The physical signal is encoder(x)/kappa_x, so no mask transmits amplitude >1.
The known vector scale is undone electronically; its noise penalty is retained.

No fabricated device is claimed. No electronics bandwidth, ADC clipping,
alignment drift, thermal management, tracking jitter or fabrication noise.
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
from scipy.optimize import minimize_scalar

from .illumination import H,C
from .source_acceptance import score,trapezoid_weights
from .source_covariance import projected_cross_response,disk_correlation_filter

RADIUS=4.65e-3
OMEGA=math.pi*RADIUS**2
SOURCE_URL="https://raw.githubusercontent.com/pvlib/pvlib-python/v0.14.0/pvlib/data/ASTMG173.csv"


def balanced_moments(signal_mode, reference, cross, signal_bucket=None):
    """One temporal mode, unit QE: mean and unconditional photon-count variance."""
    sm=np.asarray(signal_mode)
    lo=np.asarray(reference)
    q=np.asarray(cross)
    sb=sm if signal_bucket is None else np.asarray(signal_bucket)
    if np.any(sm<0) or np.any(lo<0) or np.any(sb<sm-1e-12):
        raise ValueError("nonnegative powers and bucket >= mode required")
    if np.any(abs(q)**2>sm*lo+1e-10*np.maximum(1,sm*lo)):
        raise ValueError("cross covariance violates Cauchy-Schwarz")
    return 2*q.real,sb+lo+2*(sm*lo+np.real(q*q))


def exposure_to_target(floor, target, a, b):
    room=target**2-floor**2
    if room<=0:
        return None
    return float((a+math.sqrt(a*a+4*room*b))/(2*room))


def noise_budget(qbar, gain, targets, kappa2, reference_rate,
                 signal_bucket_rate, thermal_integral, photon_rate,
                 split, qe=0.7, signal_t=0.8, reference_t=0.8, read_e=3.0):
    """Rates before arm splitting; qbar already weighted by photon flux.

    qbar, targets: held-out B x M. signal_bucket_rate is unscaled-encoder
    energy times incident photon rate (per input/output). reference_rate =
    integral r_lambda*f d_lambda before splitting and division across outputs.
    thermal_integral = integral (r_lambda^2 / |dnu/dlambda|)*
                       (S_mode*f + Re(q_lambda^2)) d_lambda.
    """
    if not 0<split<1 or not 0<qe<=1 or photon_rate<=0:
        raise ValueError("invalid split, QE or photon rate")
    b,m=targets.shape
    den=float(np.sum(targets**2))
    kp=np.asarray(kappa2)[:,None]
    decode=gain**2*kp*m/(4*qe**2*split*(1-split)*signal_t*reference_t*photon_rate**2)
    shot=qe*(split*signal_t*signal_bucket_rate/kp
             +(1-split)*reference_t*reference_rate/m)
    thermal=2*qe**2*split*(1-split)*signal_t*reference_t/m/kp*thermal_integral
    a_shot=float(np.sum(decode*shot)/den)
    a_thermal=float(np.sum(decode*thermal)/den)
    b_read=float(np.sum(decode)*m*2*read_e**2/den)
    floor=float(np.linalg.norm(gain*qbar.real-targets)/math.sqrt(den))
    return dict(floor=floor,shot_a_s=a_shot,thermal_a_s=a_thermal,read_b_s2=b_read,
                total_a_s=a_shot+a_thermal,signal_fraction=split)


def sample_disk_field(pixels,width,wavelength,radius,seed,pad=4):
    """Stationary Gaussian field from a uniformly occupied angular-frequency disk.

    Sampling grid is plate pixels, interpolated to the propagation grid later.
    Expected point intensity is one; individual draws are NOT renormalized.
    """
    n=pixels*pad
    f=np.fft.fftfreq(n,d=width/pixels)
    disk=f[:,None]**2+f[None,:]**2 <= (radius/wavelength)**2
    rng=np.random.default_rng(seed)
    z=np.zeros((n,n),np.complex64)
    z[disk]=(rng.standard_normal(int(disk.sum()))+1j*rng.standard_normal(int(disk.sum())))/math.sqrt(2)
    field=np.fft.ifft2(z,norm="ortho")*(n/math.sqrt(int(disk.sum())))
    off=(n-pixels)//2
    # Expected reference projection for THIS angular quadrature, computed exactly.
    arg=f*width/pixels
    alpha=np.ones_like(arg)
    nz=np.abs(arg)>1e-15
    alpha[nz]=np.sin(math.pi*pixels*arg[nz])/(pixels*np.sin(math.pi*arg[nz]))
    expected_ref=float(np.sum(disk*(alpha[:,None]*alpha[None,:])**2)/disk.sum())
    return field[off:off+pixels,off:off+pixels].astype(np.complex64),expected_ref


def measure_powers(system,inputs,wavelength,illumination=None,chunk=8):
    import torch
    import torch.nn.functional as F
    from .system import DeviceDraw
    with torch.no_grad():
        prep=system.stack.prepare(DeviceDraw(wavelength=float(wavelength)))
        det=system.detector
        illum=None
        if illumination is not None:
            v=torch.as_tensor(illumination,device=system.stack.phases.device)
            real=F.interpolate(v.real[None,None],size=(system.cfg.plate_samples,)*2,mode="bilinear",align_corners=False)[0,0]
            imag=F.interpolate(v.imag[None,None],size=(system.cfg.plate_samples,)*2,mode="bilinear",align_corners=False)[0,0]
            illum=torch.complex(real,imag)
        modes=[];buckets=[]
        for start in range(0,len(inputs),chunk):
            z=inputs[start:start+chunk].to(device=system.stack.phases.device,dtype=system.stack.rdtype)
            u,box=system.encoder.forward_box(z)
            if illum is not None:
                u=u*illum
            field=system.stack.apply(u,prep,box)
            samples=field.flatten(-2).index_select(-1,det.region_index).reshape(len(z),det.M,det.S)
            a=(samples*det.region_weight).sum(-1)
            modes.append(a.abs().square().cpu().numpy())
            buckets.append((samples.abs().square()*det.region_valid).sum(-1).cpu().numpy())
        return np.concatenate(modes),np.concatenate(buckets)


def main():
    import torch
    from .transfer import load_run
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draws",type=int,default=16)
    p.add_argument("--endpoint-draws",type=int,default=4)
    p.add_argument("--output",default="reports/sunlight_noise")
    a=p.parse_args()
    if a.draws<8 or a.endpoint_draws<1:
        p.error("draws >= 8 and endpoint-draws >= 1")
    started=time.time()
    torch.set_num_threads(2)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    screen=json.loads(Path("reports/source_acceptance/sweep.json").read_text())
    spectrum=np.loadtxt("data/solar_reference/astmg173.csv",delimiter=",",skiprows=2)
    provenance=json.loads(Path("data/solar_reference/provenance.json").read_text())
    h=load_run(screen["run_dir"],device="cuda",with_matrix=False)
    allx=torch.load("data/acts/smollm2/L15_attn_in_eval.pt",map_location="cpu",weights_only=False)["X"]
    idx=torch.randperm(len(allx),generator=torch.Generator().manual_seed(screen["seed"]))[:screen["samples"]]
    X=allx[idx]
    n=screen["n_calibration"];V=X[n:]
    W=torch.load("data/matrices/smollm2/L15_q_proj.pt",map_location="cpu",weights_only=False)["W"].double()
    targets=(X.double()@W.T).numpy()
    T=targets[n:]
    cfg=h.system.cfg
    width=cfg.P*cfg.pitch
    amp=h.system.encoder.amp.abs().double().cpu()
    kappa2=(cfg.plate_samples**2*(V.double().abs()*amp).amax(-1).square()).numpy()
    transmission=V.double().square().sum(-1).numpy()/kappa2
    cache=Path("runs/_solar_noise/v1")
    cache.mkdir(parents=True,exist_ok=True)
    inputs_hash=hashlib.sha256(np.ascontiguousarray(X.numpy()).tobytes()
                              +(Path(screen["run_dir"])/"system.pt").read_bytes()
                              +(Path(screen["run_dir"])/"config.yaml").read_bytes()).hexdigest()[:12]
    offsets=np.array([-1.,-.75,-.5,-.25,0.,.25,.5,.75,1.])
    q_normal=[];q_solar=[];f_solar=[];mode_normal=[];bucket_normal=[]
    for delta in offsets:
        wl=cfg.wavelength+delta*1e-9
        path=cache/f"{inputs_hash}_wave_{delta:+g}.npz"
        if path.exists():
            with np.load(path) as d:
                normal=d["normal"];solar=d["solar"];fref=float(d["fref"])
                sm=d["mode"];sb=d["bucket"]
        else:
            key=(float(delta),0.0,0.0)
            old=Path(screen["cache_dir"])/(hashlib.sha256(repr(key).encode()).hexdigest()[:16]+".npz")
            with np.load(old) as d:
                normal=d["fixed"].copy()
            solar,fref=projected_cross_response(h.system,X,wl,RADIUS,chunk=8)
            sm,sb=measure_powers(h.system,V,wl)
            np.savez_compressed(path,normal=normal,solar=solar,fref=fref,mode=sm,bucket=sb)
        q_normal.append(normal);q_solar.append(solar);f_solar.append(fref)
        mode_normal.append(sm);bucket_normal.append(sb)
        print(f"{time.time()-started:.1f}s optical statistics {delta:+g} nm",flush=True)
    q_normal=np.asarray(q_normal);q_solar=np.asarray(q_solar)
    f_solar=np.asarray(f_solar);mode_normal=np.asarray(mode_normal);bucket_normal=np.asarray(bucket_normal)

    draws_mode=[];draws_bucket=[];source_ref_grid=None
    for j in range(a.draws):
        path=cache/f"{inputs_hash}_thermal_central_{j}.npz"
        if path.exists():
            with np.load(path) as d:
                sm=d["mode"];sb=d["bucket"];source_ref_grid=float(d["source_ref"])
        else:
            illumination,source_ref_grid=sample_disk_field(cfg.P,width,cfg.wavelength,RADIUS,9000+j)
            sm,sb=measure_powers(h.system,V,cfg.wavelength,illumination)
            np.savez_compressed(path,mode=sm,bucket=sb,source_ref=source_ref_grid)
        draws_mode.append(sm);draws_bucket.append(sb)
        print(f"{time.time()-started:.1f}s thermal draw {j+1}/{a.draws}",flush=True)
    draws_mode=np.asarray(draws_mode,dtype=float);draws_bucket=np.asarray(draws_bucket,dtype=float)
    sm_solar=draws_mode.mean(0);sb_solar=draws_bucket.mean(0)
    endpoint_checks=[]
    for delta in (-1.,1.):
        powers=[]
        for j in range(a.endpoint_draws):
            path=cache/f"{inputs_hash}_thermal_{delta:+g}_{j}.npz"
            if path.exists():
                with np.load(path) as d:
                    sm=d["mode"];sb=d["bucket"]
            else:
                illumination,_=sample_disk_field(cfg.P,width,cfg.wavelength+delta*1e-9,RADIUS,9000+j)
                sm,sb=measure_powers(h.system,V,cfg.wavelength+delta*1e-9,illumination)
                np.savez_compressed(path,mode=sm,bucket=sb)
            powers.append((sm,sb))
        endpoint_checks.append(dict(offset_nm=delta,
            mode_ratio=float(sum(x[0].sum() for x in powers)/draws_mode[:a.endpoint_draws].sum()),
            bucket_ratio=float(sum(x[1].sum() for x in powers)/draws_bucket[:a.endpoint_draws].sum())))
        print("Endpoint intensity check",endpoint_checks[-1],flush=True)
    independent_half_ratio=float(draws_bucket[:a.draws//2].mean()/draws_bucket[a.draws//2:].mean())
    analytic_ref=float(disk_correlation_filter(cfg.P,width,cfg.wavelength,RADIUS).mean())
    _,fref_pad8=sample_disk_field(cfg.P,width,cfg.wavelength,RADIUS,999,pad=8)

    cases=[]
    bucket_sem=float(np.std(draws_bucket.sum((1,2)),ddof=1)/math.sqrt(a.draws)/np.mean(draws_bucket.sum((1,2))))
    totals=[]
    spectra=[]
    optical_t=0.5;qe=0.7;ts=0.8;tr=0.8;read=3.0
    target=screen["int4_rtn_validation_error"]
    def make_case(label,q,ref,sm,sb,r_lambda,nodes_nm,weights_nm,thermal=True,lossless=False):
        wl=nodes_nm*1e-9
        weights=np.asarray(weights_nm)
        rates=r_lambda*weights
        R=float(rates.sum())
        qbar=np.tensordot(rates/R,q,axes=1)
        gain=float(np.sum(qbar[:n].real*targets[:n])/np.sum(qbar[:n].real**2))
        sb_rate=np.tensordot(rates,sb,axes=1)
        ref_rate=float(rates@ref)
        thermal_int=np.zeros_like(sb_rate)
        if thermal:
            # dnu/d(lambda_nm), absolute.
            jac=C/wl**2*1e-9
            terms=sm*ref[:,None,None]+np.real(q[:,n:]*q[:,n:])
            thermal_int=np.tensordot(weights*r_lambda*r_lambda/jac,terms,axes=1)
            if float(thermal_int.min()) < -1e-6*float(abs(thermal_int).max()):
                raise RuntimeError("negative thermal variance; covariance estimates inconsistent")
            thermal_int=np.maximum(thermal_int,0)
        active_kappa2=V.double().square().sum(-1).numpy() if lossless else kappa2
        def evaluate(split,bucket=sb_rate):
            return noise_budget(qbar[n:],gain,T,active_kappa2,ref_rate,bucket,
                                thermal_int,R,split,qe,ts,tr,read)
        optimum=minimize_scalar(lambda s: evaluate(s)["total_a_s"],
                                bounds=(1e-5,1-1e-5),method="bounded")
        # Optimize the actual target time, not a dimensionally mixed noise proxy.
        d0=evaluate(float(optimum.x))
        if d0["floor"]<target:
            optimum=minimize_scalar(lambda s: (lambda d: exposure_to_target(d["floor"],target,d["total_a_s"],d["read_b_s2"]))(evaluate(s)),
                                    bounds=(1e-5,1-1e-5),method="bounded")
        budget=evaluate(float(optimum.x))
        budget.update(label=label,source_photon_rate_s=R,source_power_w=float(np.sum(rates*H*C/wl)),
                      reference_mode_equivalent_power_w=float(np.sum(rates*ref*H*C/wl)),
                      reference_projection_fraction=ref_rate/R,gain=gain,
                      target_time_s=exposure_to_target(budget["floor"],target,budget["total_a_s"],budget["read_b_s2"]),
                      exposure_shot_only_s=exposure_to_target(budget["floor"],target,budget["shot_a_s"],0),
                      model="bucket detector; ideal lossless input shaping" if lossless else "bucket detector; passive uniform-beam input mask")
        if thermal and "reference filter only" in label:
            bounds=[]
            for factor in (max(0,1-2*bucket_sem),1+2*bucket_sem):
                d=evaluate(float(optimum.x),sb_rate*factor)
                bounds.append(exposure_to_target(d["floor"],target,d["total_a_s"],d["read_b_s2"]))
            budget["bucket_mc_approx_2sem_time_bounds_s"]=bounds
        # Ideal output mode filtering: same mean, fewer signal background photons.
        mode_rate=np.tensordot(rates,sm,axes=1)
        mode_budget=evaluate(float(optimum.x),mode_rate)
        budget["output_mode_filter_time_s"]=exposure_to_target(mode_budget["floor"],target,mode_budget["total_a_s"],mode_budget["read_b_s2"])
        cases.append(budget)
        for t in np.geomspace(1e-7,1e4,250):
            totals.append(dict(label=label,exposure_s=float(t),expected_error=float(math.sqrt(budget["floor"]**2+budget["total_a_s"]/t+budget["read_b_s2"]/t**2))))
        print("CASE",json.dumps(budget),flush=True)

    for band in (0.5,1.,2.):
        select=np.flatnonzero(abs(offsets)<=band/2)
        nodes=940.+offsets[select]
        weights=trapezoid_weights(nodes)*band
        E=np.interp(nodes,spectrum[:,0],spectrum[:,3])
        wl=nodes*1e-9
        photons=E/(H*C/wl)
        # One polarization; terrestrial spectrum already includes atmospheric loss.
        full=photons*width**2*optical_t/2
        single=photons*wl**2/OMEGA*optical_t/2
        spectra.append(dict(bandwidth_nm=band,nodes_nm=nodes.tolist(),weights_nm=weights.tolist(),
                            direct_w_m2_nm=E.tolist(),full_source_w=float(weights@(E*width**2*optical_t/2)),
                            single_mode_source_w=float(weights@(E*wl**2/OMEGA*optical_t/2))))
        make_case(f"Sun {band:g} nm; reference filter only",q_solar[select],f_solar[select],
                  np.broadcast_to(sm_solar,(len(select),)+sm_solar.shape),
                  np.broadcast_to(sb_solar,(len(select),)+sb_solar.shape),
                  full,nodes,weights)
        make_case(f"Sun {band:g} nm; both arms mode filtered",q_normal[select],np.ones(len(select)),
                  mode_normal[select],bucket_normal[select],single,nodes,weights)
        if band==2.:
            make_case("Sun 2 nm; mode filtered, lossless encoder",q_normal[select],np.ones(len(select)),
                      mode_normal[select],bucket_normal[select],single,nodes,weights,lossless=True)
    center=4
    laser_rate=1e-3/(H*C/cfg.wavelength)
    make_case("Laser 1 mW",q_normal[center:center+1],np.ones(1),
              mode_normal[center:center+1],bucket_normal[center:center+1],
              np.array([laser_rate]),np.array([940.]),np.ones(1),thermal=False)
    make_case("Laser 1 mW; lossless encoder",q_normal[center:center+1],np.ones(1),
              mode_normal[center:center+1],bucket_normal[center:center+1],
              np.array([laser_rate]),np.array([940.]),np.ones(1),thermal=False,lossless=True)

    result=dict(schema=1,target_error=target,cases=cases,spectra=spectra,
                input_transmission=dict(median=float(np.median(transmission)),min=float(transmission.min()),max=float(transmission.max())),
                plate_width_m=width,input_samples=len(X),validation_samples=len(V),
                assumptions=dict(optical_transmission=optical_t,qe=qe,signal_arm_t=ts,reference_arm_t=tr,read_electrons_per_port=read,
                                 source_radius_rad=RADIUS,source_polarizations=1,spectrum="ASTM G173-03 direct column, piecewise linear interpolation",
                                 spectral_resolution_notice="Reference table is 1 nm near 940 nm; sub-nm spectral features are unresolved."),
                numerical_checks=dict(central_draws=a.draws,endpoint_draws=a.endpoint_draws,
                    independent_half_bucket_ratio=independent_half_ratio,endpoint_checks=endpoint_checks,
                    analytic_reference_fraction=analytic_ref,fft_reference_fraction_pad4=source_ref_grid,
                    fft_reference_fraction_pad8=fref_pad8,
                    bucket_mc_relative_sem=float(np.std(draws_bucket.sum((1,2)),ddof=1)/math.sqrt(a.draws)/np.mean(draws_bucket.sum((1,2))))),
                provenance=provenance,elapsed_s=time.time()-started,
                limitations=["Frozen scalar nondispersive plates; not a full LLM or a fabricated device.",
                             "Thermal signal intensities sampled at central wavelength, endpoint checks bound this approximation.",
                             "Source Gaussian fields sampled on plate-pixel grid then interpolated to field grid.",
                             "Uniform single-mode reference projection and ideal reference redistribution over output regions.",
                             "Exact passive-mask scaling under a uniform beam; alternative encoders can change transmission.",
                             "No dark current, ADC clipping, background daylight leaking around the optical path, drift, weather, tracking or fabrication errors.",
                             "Exposure-only expected relative RMS criterion; not token latency, worst-case error or guaranteed throughput."])
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (out/"exposure_curves.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(totals[0]));writer.writeheader();writer.writerows(totals)
    report(out,result,totals,spectrum)
    print("Saved",out,"elapsed",time.time()-started,flush=True)


def report(out,result,curves,spectrum):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases=result["cases"]
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    chosen=[c for c in cases if (c["label"].startswith("Sun 2") or c["label"].startswith("Laser")) and "lossless" not in c["label"]]
    for c in chosen:
        points=[r for r in curves if r["label"]==c["label"]]
        axes[0].loglog([r["exposure_s"] for r in points],[r["expected_error"] for r in points],label=c["label"])
    axes[0].axhline(result["target_error"],color="black",linestyle=":",label="INT4-RTN target")
    axes[0].set(xlabel="Exposure per matrix-vector calculation (s)",ylabel="Expected relative RMS error",ylim=(.04,10),title="Same detector and input-mask model")
    axes[0].legend(fontsize=7);axes[0].grid(True,which="both",alpha=.2)
    diameters=np.geomspace(.01,100,200)*1e-3
    area=math.pi*diameters**2/4
    nodes=np.linspace(939,941,401)
    irradiance=np.interp(nodes,spectrum[:,0],spectrum[:,3])
    Eband=float(np.trapezoid(irradiance,nodes))
    pmode=float(np.trapezoid(irradiance*(nodes*1e-9)**2/OMEGA*.5*.5,nodes))
    collected=area*Eband*.5*.5
    axes[1].loglog(diameters*1e3,collected,label="Total collected power")
    axes[1].loglog(diameters*1e3,np.minimum(collected,pmode),label="One-mode radiometric upper bound")
    axes[1].axhline(1e-3,color="gray",linestyle=":",label="1 mW laser example")
    axes[1].set(xlabel="Collector diameter (mm)",ylabel="Power after 2 nm band + one polarization (W)",
                title="Bigger collector adds independent modes")
    axes[1].legend(fontsize=7);axes[1].grid(True,which="both",alpha=.2)
    axes[1].annotate("100 mm: about 1.6 mW total",xy=(100,collected[-1]),xytext=(.6,3e-5),
                     arrowprops=dict(arrowstyle="->",color="black"),fontsize=8)
    fig.suptitle("Conditional photon budget - actual optics and electronics still require a bench test",fontsize=11)
    fig.tight_layout();fig.savefig(out/"photon_budget.png",dpi=170);plt.close(fig)
    lines=["# Sunlight photons and readout noise","",
        "## Plain-language finding","",
        "Sunlight can supply ample TOTAL photons. This design reads signed answers by comparing the signal with one spatial reference mode. The source power correlated with that one reference is the limiting quantity.",
        "A 10 cm collector supplies about 1.6 mW after this 2 nm band, one polarization and 50% optical transmission in the reference spectrum. Its optimistic one-mode power limit is about 2.6 nW. Focusing changes area and angle together; it cannot passively merge arbitrary independent modes into a brighter copy of one mode.",
        "The two-power distinction is essential: the broad signal beam can retain a correct ensemble-mean answer while most extra power supplies no additional first-order correlation with the filtered reference.",
        "For the modeled 2.17 mm square aperture, allowing the broad signal beam increases total input power by about 360 times, but the reference-only construction takes about 113 seconds versus about 92 seconds with both arms mode filtered.",
        "Those seconds are for one 576 x 576 matrix-vector calculation with the simple passive mask. Ideal lossless input shaping lowers the modeled solar time to about 0.069 seconds; it does not establish an affordable input encoder or a full-model token rate.",
        "",
        "## Model scope","",
        "This supersedes exposure claims made with a guessed 50% input-encoding transmission. It is still a conditional model, not hardware validation.",
        "The original calculation's restrictive whole-beam filter was an architecture choice. This study also counts a broad signal beam with only a projected reference.",
        "", "## What is being counted","",
        "Total incident photons, signal photons after the actual passive input mask, photons reaching detector regions, reference-mode photons, signal/reference cross correlation, shot noise, thermal excess noise and per-exposure read noise.",
        "Extra unmatched photons do not necessarily spoil the mean answer, but they can increase shot noise. Retained reference power is not itself the full information budget.",
        "", "## Common assumptions",""]
    lines += ["- "+str(k)+": "+str(v) for k,v in result["assumptions"].items()]
    lines += [f"- Active square width {result['plate_width_m']*1e3:.5g} mm; 64 calibration and 64 validation vectors.",
              f"- Uniform-beam passive-mask transmission: median {100*result['input_transmission']['median']:.4g}%, range {100*result['input_transmission']['min']:.4g}-{100*result['input_transmission']['max']:.4g}%.",
               "- This loss applies to both source types in this comparison. A different encoder could improve it.",
              "- Lossless-encoder rows are optimistic single-mode input-shaping bounds, not a demonstrated affordable component.",
              "", "## Results","",
              "| Source | Total source power | Equivalent power in reference mode before splitting | Ideal error floor | Exposure to target |",
              "|---|---:|---:|---:|---:|"]
    for c in cases:
        t=c["target_time_s"]
        lines.append(f"| {c['label']} | {c['source_power_w']:.5g} W | {c['reference_mode_equivalent_power_w']:.5g} W | {100*c['floor']:.4g}% | {t:.5g} s |" if t is not None else
                     f"| {c['label']} | {c['source_power_w']:.5g} W | {c['reference_mode_equivalent_power_w']:.5g} W | {100*c['floor']:.4g}% | no finite exposure |")
    lines+=["",f"Target: {100*result['target_error']:.5g}% relative activation error, matched to INT4-RTN on these validation vectors.",
            "Every source has its gain calibrated on separate calibration vectors. Split ratios are optimized for the target exposure.",
            "Times exclude loading inputs, ADC bandwidth, attention, nonlinear operations and other model layers.",
            "", "![Photon budget](photon_budget.png)","",
            "## Why more sunlight may not increase this readout's information rate","",
            "A larger collector can gather more total power. At fixed beam area that entails a larger angular spread; keeping both unchanged would violate radiance conservation.",
            "This architecture uses a single spatial reference mode. Increasing angular mode count raises total power but lowers the fraction coupled into that reference mode. Their product tends toward the source brightness per mode.",
            "The filtered-reference construction can preserve the ensemble-mean answer while this saturation still applies. It does not make all of the broad beam equivalent to one brighter coherent beam.",
            "A design that uses many modes as independent useful calculation/readout channels is a different possibility; this one-reference model does not rule it out.",
            "", "## Numerical checks","","```json",json.dumps(result["numerical_checks"],indent=2),"```",
            "", "## Limitations",""]
    lines+=["- "+s for s in result["limitations"]]
    lines+=["","## Sources and reproduction","",
            "- [ASTM reference conditions and direct/global distinction](https://www.nlr.gov/grid/solar-resource/spectra-am1.5).",
            "- [Pinned pvlib copy of the NREL-origin reference data]("+SOURCE_URL+").",
            "- [Mode-selective homodyne detection theory](https://doi.org/10.1103/PhysRevA.96.063829).",
             "- [Illumination throughput and etendue](https://optics.ansys.com/hc/en-us/articles/42661769138451-Background-theory-and-concepts-of-illumination-design).",
            "- Solar data provenance and checksum: summary.json and data/solar_reference/provenance.json.",
            "- Reproduce: scripts/wsl python -m owc.solar_noise.",
            "- Cached wave statistics: runs/_solar_noise/v1. No pretrained plates were changed.",""]
    (out/"README.md").write_text("\n".join(lines))


if __name__=="__main__":
    main()

r"""Reproducible, CPU-bounded design-space study; no hardware claims or purchases.

Run: .\scripts\wsl.ps1 env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/study_system_levers.py
Results live under reports/system_levers, outside existing g3 gate ingestion.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
import torch
from owc.baselines import quantize_rtn
from owc.levers import (fit_gain, relative_error, fixed_score, quantize_midrise,
                        clipping_stats, magnitude_encode, signed_encode,
                        homodyne_draw, summarize_draws, transition_field)
from owc.levers import outlier_split
from owc.sharing import Stage, Resources, v4_stages, simulate, photon_cost

OUT = ROOT / "reports/system_levers"
RUN = ROOT / "runs/capacity_smollm_q/24e9d8efd1"


def read(p): return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name, d):
    d["provenance"]=dict(created_utc=datetime.now(timezone.utc).isoformat(),
                         study_script_sha256=sha(__file__),
                         levers_sha256=sha(ROOT/"owc/levers.py"),
                         sharing_sha256=sha(ROOT/"owc/sharing.py"))
    (OUT/name).write_text(json.dumps(d,indent=2,allow_nan=False),encoding="utf-8")


def audit():
    rows=[]
    for p in sorted((ROOT/"runs/_g3").glob("ablate*.json")):
        d=read(p); l=d["layers"]["15"]
        rows.append(dict(name=p.stem, source=str(p.relative_to(ROOT)),sha256=sha(p),
                         evidence="historical_simulation", delta_ppl=l["delta"].get("optical_all_noisy"),
                         threshold=l["g3_threshold_delta"],
                         tokens=d.get("eval",{}).get("n_predicted_tokens"),
                         seconds=d.get("seconds"),
                         passed=l["delta"].get("optical_all_noisy",math.inf)<=l["g3_threshold_delta"]))
    noise=[]
    for p in sorted((ROOT/"runs/noise_g2").glob("*/metrics.json")):
        d=read(p)
        noise.append(dict(source=str(p.relative_to(ROOT)),name=d.get("name"),label=d.get("label"),
                          notes=d.get("notes"),mc=d.get("mc"),gates=d.get("gates"),
                          config=read_yaml(p.parent/"config.yaml").get("noise")))
    result=dict(ablation=rows,noise_runs=noise,
                caveats=["Historical runs are reused, not repeated hardware measurements.",
                         "Ablations are one layer of SmolLM2; do not establish full-network quality.",
                         "Some historical runs are single-device/noise draws; inspect source records."])
    write("audit.json",result)
    return result


def read_yaml(p):
    import yaml
    return yaml.safe_load(Path(p).read_text())


def frozen_experiments(draws=12):
    torch.set_num_threads(2)
    trpath=ROOT/"data/acts/smollm2/L15_attn_in_train.pt"
    evpath=ROOT/"data/acts/smollm2/L15_attn_in_eval.pt"
    wp=ROOT/"data/matrices/smollm2/L15_q_proj.pt"
    xt=torch.load(trpath,map_location="cpu",weights_only=False)["X"][:2048].double().numpy()
    xe=torch.load(evpath,map_location="cpu",weights_only=False)["X"][:2048].double().numpy()
    w=torch.load(wp,map_location="cpu",weights_only=False)["W"].double().numpy()
    c=np.load(RUN/"C_opt.npy").astype(np.complex128)
    w4=quantize_rtn(torch.from_numpy(w).float(),4,group_size=128).double().numpy()
    tc,te=xt@w.T,xe@w.T
    cc,ce=xt@c.T,xe@c.T
    gain=fit_gain(cc.real,tc)
    e4=relative_error(xe@w4.T,te)
    eta=float(np.sum(np.abs(cc)**2)/np.sum(xt**2))
    result=dict(evidence="new_frozen_transfer_simulation",matrix="SmolLM2 L15 q_proj 576x576",
                calibration=dict(split="WikiText-2 train",n=len(xt),gain=gain),
                heldout=dict(split="WikiText-2 validation",n=len(xe)),
                int4_error=e4, clean=fixed_score(ce.real,te,gain,e4),eta_mode=eta,
                source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [trpath,evpath,wp,RUN/"C_opt.npy"]},
                caveats=["Fixed thin-plate transfer, not a VCSEL or modulator dynamics model.",
                         "Only a 576x576 matrix is tested; no 4096x4096 optical capability is inferred.",
                         "Magnitude-plus-sign encoding uses more states than a bipolar DAC of the same magnitude bit count."])
    print("ADC calibration / clipping sweep",flush=True)
    adc=[]
    for kind in ("global","per_channel"):
        rms=np.sqrt(np.mean(cc.real**2,axis=0 if kind=="per_channel" else None))
        rms=np.maximum(rms,1e-30)
        for bits in [4,6,8,10,12]:
            for clip in [2,4,6,8,12,16,24,32]:
                r=clip*rms
                yc=quantize_midrise(cc.real,r,bits);ye=quantize_midrise(ce.real,r,bits)
                g=fit_gain(yc,tc)
                adc.append(dict(range_mode=kind,bits=bits,clip_rms=clip,gain=g,
                                calibration_error=relative_error(g*yc,tc),
                                **fixed_score(ye,te,g,e4),clipping=clipping_stats(ce.real,r)))
    result["adc"]=adc
    # Select on calibration data only. Validation curves are exploratory, not a tuned final holdout.
    best=min((r for r in adc if r["bits"]==8 and r["range_mode"]=="global"),key=lambda r:r["calibration_error"])
    result["adc8_selected_on_calibration"]=best
    print("Input transfer / field-state sweep",flush=True)
    enc=[]
    variants=[("signed_field",b) for b in (4,6,8)]+[(m,b) for m in ("field","brightness_unaware","intensity_calibrated") for b in (4,6,8)]
    for mode,bits in variants:
        f=(lambda x:signed_encode(x,bits)) if mode=="signed_field" else (lambda x:magnitude_encode(x,bits,mode))
        yc=(f(xt)@c.T).real;ye=(f(xe)@c.T).real;g=fit_gain(yc,tc)
        enc.append(dict(mode=mode,bits=bits,magnitude_plus_ideal_sign=mode!="signed_field",
                        calibration_gain=g,**fixed_score(ye,te,g,e4)))
    result["encoder"]=enc
    print("Hybrid outlier bypass (paid digital work)",flush=True)
    rank=np.argsort(np.mean(xt**2,axis=0))[::-1]
    hybrid=[]
    for n in (0,3,6,12,29,58):
        idx=rank[:n]
        xc,dc=outlier_split(xt,w,idx);xe0,de=outlier_split(xe,w,idx)
        for bits in (4,6,8):
            yc=(signed_encode(xc,bits)@c.T).real
            ye=(signed_encode(xe0,bits)@c.T).real
            g=fit_gain(yc,tc-dc)
            err=relative_error(g*ye+de,te)
            hybrid.append(dict(bypassed_channels=n,input_bits=bits,indices=idx.tolist(),
                               digital_mac_fraction=n/w.shape[1],digital_macs_per_vector=n*w.shape[0],
                               digital_weight_bytes_bf16=n*w.shape[0]*2,
                               error=err,int4_ratio=err/e4,matches_int4=err<=e4,
                               calibration_gain=g))
    result["hybrid_outliers"]=hybrid
    print("Photon / detector sweep",flush=True)
    photons=[]
    rms=float(np.sqrt(np.mean(cc.real**2)))
    for nph in (10,30,100,300,1000,3000,10000,30000):
        for read_noise in (0.,.5,2.):
            for adc_on in (False,True):
                errors=[]
                for seed in range(draws):
                    y=homodyne_draw(ce,cc,nph,read_noise,seed=seed)
                    if adc_on:y=quantize_midrise(y,best["clip_rms"]*rms,8)
                    errors.append(relative_error(gain*y,te))
                photons.append(dict(photons=nph,read_noise=read_noise,adc8=adc_on,
                                    **summarize_draws(errors,e4)))
    result["photons"]=photons
    print("Encoder / reference phase tolerance sweep",flush=True)
    rng=np.random.default_rng(518)
    ev_idx=rng.choice(len(xe),min(512,len(xe)),replace=False)
    xs,ts=xe[ev_idx],te[ev_idx]
    es4=relative_error(xs@w4.T,ts)
    static=[]
    for lever,values in [("input_amplitude_sigma",[0,.005,.01,.02,.05,.1,.2]),
                         ("input_phase_sigma_rad",[0,.01,.02,.05,.1,.2,.4])]:
        for value in values:
            errs=[]
            for seed in range(draws):
                r=np.random.default_rng(1000+seed)
                g=(1+value*r.normal(size=c.shape[1])) if lever=="input_amplitude_sigma" else np.exp(1j*value*r.normal(size=c.shape[1]))
                y=(xs@(c*g[None,:]).T).real
                errs.append(relative_error(gain*y,ts))
            static.append(dict(lever=lever,value=value,heldout_n=len(xs),int4_error=es4,
                               calibration="fixed clean train gain; no per-draw refit",**summarize_draws(errs,es4)))
    result["input_static"]=static
    reference=[]
    for phase in np.linspace(-math.pi,math.pi,65):
        y=(ce*np.exp(-1j*phase)).real
        # Known fixed route phase can be canceled by an equal LO phase adjustment.
        reference.append(dict(phase_rad=float(phase),**fixed_score(y,te,gain,e4),
                              compensated_error=relative_error(gain*(ce*np.exp(-1j*phase)*np.exp(1j*phase)).real,te)))
    result["route_phase"]=reference
    jit=[]
    for sigma in (0,.01,.02,.05,.1,.2,.4):
        errs=[relative_error(gain*homodyne_draw(ce,cc,3000,phase_jitter=sigma,seed=s),te) for s in range(draws)]
        jit.append(dict(sigma_rad=sigma,photons=3000,**summarize_draws(errs,e4)))
    result["reference_jitter"]=jit
    print("Combined encoder + phase + readout envelope",flush=True)
    joint=[]
    xcal=xt[:512];tcal=tc[:512]
    for bits in (4,6,8):
        qcal=signed_encode(xcal,bits);qev=signed_encode(xs,bits)
        for sigma in (0.,.02,.1):
            errors={(n,j):[] for n in (100,300,1000,3000,10000) for j in (0.,.02)}
            for seed in range(draws):
                gen=np.random.default_rng(3000+seed)
                channel_gain=(1+.01*gen.normal(size=c.shape[1]))*np.exp(1j*sigma*gen.normal(size=c.shape[1]))
                cm=c*channel_gain[None,:]
                cc2=qcal@cm.T;ce2=qev@cm.T
                g=fit_gain(cc2.real,tcal)
                for n,jitter in errors:
                    y=homodyne_draw(ce2,cc,n,.5,jitter,seed)
                    y=quantize_midrise(y,best['clip_rms']*rms,8)
                    errors[(n,jitter)].append(relative_error(g*y,ts))
            for (n,jitter),values in errors.items():
                joint.append(dict(input_bits=bits,input_phase_sigma_rad=sigma,input_amp_sigma=.01,
                                  reference_jitter_rad=jitter,photons=n,adc_bits=8,adc_clip_rms=best['clip_rms'],
                                  heldout_n=len(xs),int4_error=es4,
                                  calibration='512 train vectors; one scalar per device, frozen on validation',
                                  photon_normalization='clean full train transfer, fixed across encoder impairments',
                                  **summarize_draws(values,es4)))
    result['joint_envelope']=joint
    print("Physical normalization / fixed-carrier readout envelope",flush=True)
    normalization=[]
    for bits in (6,8):
        qcal=signed_encode(xt,bits);qev=signed_encode(xe,bits)
        ac=np.maximum(np.max(np.abs(xt),axis=1,keepdims=True),1e-30)
        ae=np.maximum(np.max(np.abs(xe),axis=1,keepdims=True),1e-30)
        for mode in ('variable_physical_field','fixed_carrier_digital_rescale'):
            xc=qcal if mode=='variable_physical_field' else qcal/ac
            xv=qev if mode=='variable_physical_field' else qev/ae
            restore_c=1. if mode=='variable_physical_field' else ac
            restore_v=1. if mode=='variable_physical_field' else ae
            cr=xc@c.T;vr=xv@c.T
            rnorm=np.sqrt(np.mean(cr.real**2))
            options=[]
            for clip in (4,6,8,12,16,24):
                qc=quantize_midrise(cr.real,clip*rnorm,8)*restore_c
                gg=fit_gain(qc,tc)
                options.append((relative_error(gg*qc,tc),clip,gg))
            _,clip,gg=min(options)
            eta_norm=float(np.sum(np.abs(cr)**2)/np.sum(xc**2))
            for nph in (100,1000,10000):
                errors=[]
                for seed in range(draws):
                    y=homodyne_draw(vr,cr,nph,.5,.02,seed)
                    y=quantize_midrise(y,clip*rnorm,8)*restore_v
                    errors.append(relative_error(gg*y,te))
                normalization.append(dict(mode=mode,input_bits=bits,photons=nph,adc_bits=8,adc_clip_rms=clip,
                                          eta_mode=eta_norm,mean_source_signal_j=photon_cost(c.shape[0],nph,eta_norm)['source_signal_j'],
                                          **summarize_draws(errors,e4)))
    result['normalization_envelope']=normalization
    # This synthetic transition curve tests a hypothesis, not a fitted time constant.
    prev=ce[np.roll(np.arange(len(ce)),1)]
    settling=[]
    for case,phase in (("vector_only",0.),("vector_plus_route_phase",1.0)):
        for t in np.linspace(0,12,49):
            y=transition_field(prev,ce,float(t),1.,2.,phase).real
            settling.append(dict(case=case,delay_tau=float(t),phase_tau_over_amplitude_tau=2.,
                                 **fixed_score(y,te,gain,e4)))
    result["synthetic_settling"]=settling
    write("frozen.json",result)
    return result


def wave_geometry():
    from owc.config import OpticsConfig
    from owc.system import OpticalSystem, DeviceDraw
    from owc.noise import sample_draw
    from owc.config import NoiseConfig
    from owc.noise import make_generator
    d=read(ROOT/"viz/demo_data.json");meta=d["optics"]
    x=np.asarray(d["X"],dtype=float);w=np.asarray(d["W"],dtype=float)
    target=x@w.T;cal=slice(0,16);ev=slice(16,None)
    ref=np.asarray(d["C_re"])+1j*np.asarray(d["C_im"])
    levels=torch.tensor(d["levels"],dtype=torch.float64)
    def system(scale=1.,scale_gaps=True,oversample=4):
        cfg=OpticsConfig(P=meta["P"],K=meta["K"],oversample=oversample,pad_factor=meta["pad_factor"],
                         levels=16,pitch_wl=meta["pitch"]/meta["wavelength"]*scale,
                         d_rel=1. if scale_gaps else 1./scale**2,dtype="complex128")
        s=OpticalSystem(cfg,N=d["N"],M=d["M"],device="cpu")
        with torch.no_grad():s.stack.phases.copy_(levels*(2*math.pi/16))
        return s
    def C(s,draw=None):
        with torch.no_grad():return s.effective_matrix(draw,complex=True,chunk=4).cpu().numpy()
    base=system();c0=C(base);y0=(x@c0.T).real;gain=fit_gain(y0[cal],target[cal])
    w4=quantize_rtn(torch.tensor(w).float(),4,group_size=128).double().numpy()
    e4=relative_error((x@w4.T)[ev],target[ev])
    result=dict(evidence="new_scalar_wave_simulation",matrix="Frozen 16x16 browser demo",heldout_n=len(x[ev]),
                calibration_n=16,source_sha256=sha(ROOT/"viz/demo_data.json"),
                browser_matrix_relative_difference=relative_error(c0,ref),int4_error=e4,
                baseline=fixed_score(y0[ev],target[ev],gain,e4),
                caveats=["Small frozen device; not evidence that a 4096-channel design compiles.",
                         "Thin-plate scalar propagation; no thick-plate/RCWA correction here.",
                         "Changed geometry is calibrated once on 16 vectors; no retraining.",
                         "Global free-space carrier phase is removed by the repo convention; a physical reference must track it."])
    fine=C(system(oversample=8))
    result["oversample4_vs8_matrix_difference"]=relative_error(c0,fine)
    rows=[]
    for scale in (1,2,4,8,16):
        for matching in (False,True):
            s=system(scale,matching);c=C(s);yc=(x@c.T).real;g=fit_gain(yc[cal],target[cal])
            rows.append(dict(scale=scale,quadratic_gaps=matching,pitch_um=s.cfg.pitch*1e6,
                             plate_width_mm=s.cfg.P*s.cfg.pitch*1e3,total_gap_mm=sum(s.cfg.gaps())*1e3,
                             matrix_change=relative_error(c,c0),eta=float(np.sum(np.abs(x[ev]@c.T)**2)/np.sum(x[ev]**2)),
                             **fixed_score(yc[ev],target[ev],g,e4)))
    result["scaling"]=rows
    refined=[]
    for scale in (1,4,16):
        c=C(system(scale,True,oversample=8));yc=(x@c.T).real;g=fit_gain(yc[cal],target[cal])
        refined.append(dict(scale=scale,oversample=8,**fixed_score(yc[ev],target[ev],g,e4)))
    result['refined_scaling_checks']=refined
    perturb=[]
    for field,vals in [("gap_rel",[0,.00025,.0005,.001,.0025,.005,.01]),
                       ("shift_px",[0,.01,.025,.05,.1,.25,.5]),
                       ("edge_rounding",[0,.005,.01,.025,.05,.1])]:
        print("wave perturbation",field,flush=True)
        for value in vals:
            errs=[]
            for seed in range(4):
                draw=sample_draw(NoiseConfig(**{field:value}),base,make_generator(77+seed))
                c=C(base,draw);y=(x@c.T).real
                # One device-level scalar calibration is allowed, using calibration vectors only.
                g=fit_gain(y[cal],target[cal]);errs.append(relative_error(g*y[ev],target[ev]))
            perturb.append(dict(lever=field,value=value,draws=4,**summarize_draws(errs,e4)))
    result["perturbations"]=perturb
    write("geometry.json",result)
    return result


def scheduling(eta):
    cfg=read(OUT/"v4pro_config.json")
    grid=[]
    for width in (256,576,1024,2048,4096):
        for banks in (1,2,4,8,16,32):
            for readers in sorted(set((1,banks,4*banks))):
                for fan in (1,4):
                    for rails in (1,2):
                        r=Resources(input_width=width,output_width=width,encoder_banks=banks,
                                    readout_banks=readers,broadcast=fan,rails=rails)
                        a=simulate(v4_stages(cfg),r)
                        grid.append(dict(resources=asdict(r),**{k:v for k,v in a.items() if k!="stages"}))
    timing=[]
    for latency,enc_interval,read_interval in [(1,1,1),(10,10,10),(10,1,1),(10,1,10),(100,100,100)]:
        for banks in (1,2,4,8,16,32):
            for readers in sorted(set((1,banks,4*banks))):
                r=Resources(encoder_banks=banks,readout_banks=readers,latency_us=latency,
                            encoder_interval_us=enc_interval,readout_interval_us=read_interval)
                a=simulate(v4_stages(cfg),r)
                timing.append(dict(resources=asdict(r),**{k:v for k,v in a.items() if k!="stages"}))
    fusion=[]
    for width in (576,4096):
        for fuse in (False,True):
            r=Resources(input_width=width,output_width=width,encoder_banks=8,readout_banks=8)
            stages=v4_stages(cfg,fuse)
            a=simulate(stages,r)
            fusion.append(dict(width=width,fused_output=fuse,optical_stages=len(stages),
                               active_dense_weights=sum(s.n_in*s.n_out*s.copies for s in stages),
                               **{k:v for k,v in a.items() if k!="stages"}))
    base=simulate(v4_stages(cfg),Resources())
    energy=[]
    for branches in (1,4,16,64):
        for loss in (0,3,6,12):
            for exposure in (.1,1,10,100):
                p=photon_cost(4096,1000,eta,loss,exposure_us=exposure,branches=branches)
                energy.append(dict(branches=branches,route_loss_db=loss,exposure_us=exposure,
                                   eta_assumed_from_576_demo=eta,**p))
    result=dict(evidence="conditional_schedule_and_energy_accounting",config_sha256=sha(OUT/"v4pro_config.json"),
                dimensions={k:cfg[k] for k in ("hidden_size","num_hidden_layers","num_attention_heads","head_dim","num_experts_per_tok","n_shared_experts")},
                baseline=base,resource_grid=grid,timing=timing,fusion=fusion,energy=energy,
                caveats=["Optical timings are hypothetical; NONE were measured on hardware.",
                         "Global all-to-all routing/collection and route phase calibration are assumed, not engineered.",
                         "Only major linear maps are modeled. Compressors, router scores, HC, norms, nonlinearities, attention, accumulation and transfers need a digital time budget.",
                         "Stage barriers are conservative; expert branch interleaving could improve scheduling.",
                         "Broadcast reserves a detector bank per branch; its table holds exposure time fixed and requires more source power.",
                         "Energy is a signal-only lower bound; LO, encoder loss, wall-plug efficiency, drivers, cooling and phase control are excluded.",
                         "The 576-channel efficiency is a scenario assumption when applied to a 4096-wide bank.",
                         "No area, accuracy or fabrication feasibility is implied by a tile dimension."])
    write("scheduling.json",result)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--section',choices=['all','frozen','geometry','schedule','audit'],default='all');ap.add_argument('--draws',type=int,default=12);a=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);started=time.time()
    if a.section in ('all','audit'): print('Audit historical evidence',flush=True);audit()
    if a.section in ('all','frozen'): print('Frozen transfer experiments',flush=True);frozen_experiments(a.draws)
    if a.section in ('all','geometry'): print('Small wave-geometry experiments',flush=True);wave_geometry()
    if a.section in ('all','schedule'):
        eta=read(OUT/'frozen.json')['eta_mode'] if (OUT/'frozen.json').exists() else 1e-4
        print('Resource-limited scheduling and photon accounting',flush=True);scheduling(eta)
    write('last_run.json',dict(section=a.section,seconds=time.time()-started,script_sha256=sha(__file__),
                               sharing_sha256=sha(ROOT/'owc/sharing.py'),levers_sha256=sha(ROOT/'owc/levers.py'),
                               torch=torch.__version__,numpy=np.__version__,hardware_measurements=0))
    print('FINISHED',a.section,'seconds',round(time.time()-started,2),flush=True)


if __name__=='__main__': main()

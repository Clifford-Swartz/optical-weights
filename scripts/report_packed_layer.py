"""P2 integrated shared-layer evidence in the existing self-contained report."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def packed_layer_section(root,out,plots,image,table):
    folder=out/'packed_p2';progress_path=folder/'wave_progress.json'
    if not progress_path.exists():return ''
    p=json.loads(progress_path.read_text());fine_path=folder/'matrix_os8.json';coarse_path=folder/'matrix_os4.json'
    result='<section id="packed-layer"><h2>One shared layer: construction, source and routing together.</h2>'
    result+='<p>P2 packs all 864 existing 64×64 matrix regions into 54 complete 4×4 modules: 216 shared phase plates and 3,538,944 fixed weights. The seven projections share one 64-mode source bank and one selected 64-mode receiver. Modules can hold regions from different projections. All masks remain unchanged.</p>'
    completed=sum((folder/f'm{mid:02d}_os{grid}.json').exists() for grid in [4,8] for mid in range(54))
    result+=f'<div class="note"><strong>Wave campaign: {completed}/108 module/grid jobs completed.</strong> Coarse grid 4 and reference grid 8 are run on every module. Completed reference fields are required for the primary result. This is one sampled complete layer assembly, not a production-yield estimate.</div>'
    path=fine_path if fine_path.exists() else coarse_path if coarse_path.exists() else None
    if path is None:
        result+='<p>Whole-layer source and ADC calibration, accuracy and model-quality results are pending. The source carrier and ADC range will be common across all 864 reads; both input and output selection will contribute transients and loss.</p></section>';return result
    data=json.loads(path.read_text());grid=data['oversample'];is_fine=grid==8
    summary_path=folder/'summary.json';complete=False
    if summary_path.exists():
        summary=json.loads(summary_path.read_text())
        complete=summary['complete']
        if summary['complete']:
            verdict='PASS' if summary['primary_gate'] else 'FAIL'
            preserved=summary['selected_numerical_controls_preserve_primary_decision']
            result+=f'<div class="note"><strong>Registered simulation gate: {verdict}.</strong> The primary must match INT4 in every full projection and in all three end-to-end model repetitions. Selected finer-grid controls {"preserve" if preserved else "change"} the tested decisions. This is simulated one-layer evidence; no hardware has been measured.</div>'
    if not complete:
        result+='<p class="section-note"><strong>P2 assessment is still in progress.</strong> Matrix accuracy, end-to-end model quality, replay validation and the selected finer-grid controls must all be reviewed before the combined result is accepted.</p>'
    result+=f'<p><strong>{"Reference-grid" if is_fine else "Preliminary coarse-grid"} matrix results.</strong> Every region has its own training-only digital gain. One carrier setting and one ADC range serve all 864 reads, with no photon renormalization after source errors or routing loss. The primary candidate uses 8-bit field encoding, a common 10-bit ADC and the R1 modest source-error profile.</p>'
    conditions=data['conditions'];labels={'ideal_steady':'Ideal source, steady','modest_steady':'Modest, steady','primary':'Primary, timed','power3':'Timed, 3× carrier','power10':'Timed, 10× carrier','adc12':'Timed, common12 ADC','route_adc10':'Timed, per-route10 ADC'}
    entries=[]
    for name in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']:
        row=[name,next(r['R'] for r in data['construction'] if r['name']==name)]
        row += [next(r['median_R'] for r in c['rows'] if r['name']==name) for c in conditions]
        entries.append(tuple([row[0]]+[f'{v:.3f}' for v in row[1:]]))
    result+=table(['Projection','Construction only']+[labels[c['option']] for c in conditions],entries)
    if conditions:
        names=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
        z=np.array([[next(r['median_R'] for r in c['rows'] if r['name']==name) for c in conditions] for name in names])
        fig,ax=plt.subplots(figsize=(max(7,len(conditions)*1.35),4.8),layout='constrained')
        im=ax.imshow(z,aspect='auto',cmap='RdYlGn_r',norm=TwoSlopeNorm(vmin=min(.5,float(z.min())-.01),vcenter=1,vmax=max(1.2,float(z.max())+.01)))
        ax.set_yticks(range(7),names);ax.set_xticks(range(len(conditions)),[labels[c['option']].replace(',','\n') for c in conditions],rotation=20,ha='right');ax.grid(False)
        for i in range(7):
            for j in range(len(conditions)):ax.text(j,i,f'{z[i,j]:.3f}',ha='center',va='center',fontsize=9)
        ax.set_title(f'Complete packed layer: full-projection error / INT4 (grid {grid})');fig.colorbar(im,ax=ax,label='R; required ≤ 1 for every projection')
        fig.savefig(plots/'p2-matrix.png');fig.savefig(plots/'p2-matrix.svg');plt.close(fig)
        result+='<div class="plots">'+image('p2-matrix','Each cell is the median of four dynamic readout repetitions on 1,024 validation vectors. Source, gain, ADC range and phase plates stay frozen. Power and receiver alternatives remain separate from the primary candidate.')+'</div>'
    result+='<h3>The shared readout and its history are explicit.</h3><p>The input router distributes field to a target region and unwanted paths. The output router coherently collects the selected receiver and leakage. Both undergo first-order transitions, together with the encoder. Eight transient terms are integrated analytically, retaining stale light from the preceding matrix region and phases on other modules. Local and coarse unintended power are each 0.1% per router; total input/output insertion loss is 1 dB.</p>'
    result+='<p>The exposure starts after 6 encoder τ and lasts 1 τ. Before each projection/vector job, zero code and the first route are held for 32 τ; finite zero-code leakage is included. These control/exposure intervals total 864 × 7 + 7 × 32 = 6,272 τ. Optical flight and routing delay, attention, normalization, nonlinearities, electronic transport and other digital work are additional. The monochromatic transfer model assumes appropriately timed input/output controls; it does not establish a command-to-result latency or a conversion to ns/MHz.</p>'
    factory=data['factory'];energy=data['source_carrier_energy_floor_joule_per_layer']
    result+=f'<p>Factory photon allocation is a pooled mean of 1,000 per mode-read, with route means spanning {factory["route_calibration_photons_min"]:.1f}–{factory["route_calibration_photons_max"]:.1f}. The primary carrier-only source energy floor is {energy*1e6:.3f} µJ for the active projection/guard intervals of this layer traversal. It excludes reference light, wall efficiency, electronics and idle time during digital work. A 3× or 10× source budget scales this carrier energy explicitly.</p>'
    result+='<p class="section-note">Power controls are alternative fixed factory source/receiver budgets, not automatic gain or power changes during inference. The per-route ADC diagnostic requires additional analog range-control hardware; the primary uses one common ADC range. Useful temporal-mode photon statistics refer to the coherent mode selected by the integrating receiver, not total transient optical intensity.</p>'
    model_path=folder/'model_os8.json'
    if model_path.exists():
        model=json.loads(model_path.read_text());result+='<h3>End-to-end model quality.</h3>'
        result+=table(['Layer replacement','Dynamic repeat','WikiText-2 test PPL','Matching INT4 layer'],[(r['name'],'—' if r['repeat'] is None else r['repeat'],f'{r["ppl"]:.6f}','—' if r['matches_int4'] is None else 'PASS' if r['matches_int4'] else 'FAIL') for r in model['rows']])
        result+=f'<p class="section-note">All seven static projections in layer15 are replaced simultaneously. Attention, nonlinearities, normalization and the remaining decoder layers are digital. Factory calibration stays fixed while downstream activation distributions change. Original model, INT4 and optical controls use the same batch of {model["protocol"]["window_batch"]} windows on the same 303,831 predicted tokens, 297 nonoverlapping 1,024-token windows.</p>'
    validation_path=folder/'validation_os8.json'
    parity_path=folder/'device_parity.json'
    if parity_path.exists():
        parity=json.loads(parity_path.read_text());result+=f'<p class="section-note">CPU/GPU emulation parity was checked on exact signed field codes for all seven projections, before ADC/noise. Largest relative output difference: {parity["maximum_relative_output_difference"]:.2g}. This is a software-device check, not an optical bench measurement.</p>'
    finer_path=folder/'finer_controls.json'
    if finer_path.exists():
        f=json.loads(finer_path.read_text());result+='<h3>Selected finer-grid controls.</h3>'
        result+=f'<p>Modules {", ".join(map(str,f["selected_modules"]))} were propagated at grid12 while the other 52 retain grid8. One is the anchor; the other has the largest raw grid4-to8 transfer change. Original factory gains, shared carrier power and ADC limits remain frozen. Largest full-projection R change: {f["maximum_projection_R_change"]:.4f}; changed projection decisions: {f["projection_classification_changes"]}. This is a selected numerical control, not a complete grid12 layer.</p>'
        if f['model_controls']:
            result+=table(['Numerical control','Original grid8 PPL range','Selected grid12 PPL range','Decision unchanged'],[
                (r['option'],f'{min(r["grid8_ppl"]):.6f}–{max(r["grid8_ppl"]):.6f}',f'{min(r["mixed12_ppl"]):.6f}–{max(r["mixed12_ppl"]):.6f}','YES' if r['same_classification'] else 'NO') for r in f['model_controls']])
    if validation_path.exists():
        v=json.loads(validation_path.read_text());result+=f'<p class="section-note">Reference validation: {v["modules_verified"]} module fields, {v["source_parts_verified"]} source parts, exact factory replay and {v["primary_prediction_replays"]} saved projection/noise replays. Independent full-wave spot recomputations: {len(v["field_spots"])}.</p>'
    result+='<p class="section-note">This retains thin scalar, flat parallel masks and assumed spatial modes. Plate bow, thickness, out-of-plane tilt, polarization, real steering aberrations, phase-loop dynamics and actual source/switch/ADC hardware remain unqualified. First-order effective responses and phase-selection settling are hypotheses. This is a reused validation/test protocol and one assembly; it does not qualify a whole optical model, manufacturing yield or machine wall power.</p></section>'
    return result

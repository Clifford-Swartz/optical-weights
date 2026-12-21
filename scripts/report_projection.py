"""Evidence-labeled full-projection comparison for the phone report."""
import json
import numpy as np
import matplotlib.pyplot as plt


def projection_section(root,out,plots,image,table):
    load=lambda n:json.loads((out/n).read_text()) if (out/n).exists() else None
    oracle=load('projection_oracle.json');transfer=load('projection_mono.json')
    tiled=load('projection_tiled_compiled.json');mono=load('projection_mono_compiled.json');audit=load('projection_full_audit.json')
    if oracle is None:return ''
    a=oracle['resources']['monolithic'];b=oracle['resources']['tiled64']
    entries=[('Optical input / output width','576 / 576','64 / 64'),
             ('Tile evaluations / full projection',a['tile_evaluations'],b['tile_evaluations']),
             ('Glass plate regions',a['plate_regions'],b['plate_regions']),
             ('Total phase features',f"{a['total_phase_features']:,}",f"{b['total_phase_features']:,}"),
             ('Width of one active plate region',f"{a['plate_region_width_mm']:.3f} mm",f"{b['plate_region_width_mm']:.3f} mm"),
             ('Summed gaps per stack',f"{a['summed_gaps_mm']:.1f} mm",f"{b['summed_gaps_mm']:.1f} mm"),
             ('Scalar detector results',a['scalar_detector_results'],b['scalar_detector_results']),
             ('Mean detected signal photons / projection at 1,000 per mode-read',f"{1000*a['scalar_detector_results']:,}",f"{1000*b['scalar_detector_results']:,}"),
             ('Post-readout gain multiplications',a['scalar_detector_results'],b['scalar_detector_results']),
             ('Per-stack calibration sets',1,81),
             ('Digital additions',a['digital_additions'],b['digital_additions']),
             ('Serial cycles with one width-matched readout',1,81)]
    result='<section id="full-projection"><h2>A complete 576×576 projection.</h2><p>The two paths target the same 331,776 weights of SmolLM2 layer 15 q_proj. Accuracy uses one common full-matrix INT4-RTN g128 reference, 2,048 training calibration vectors and held-out activation vectors. Each tile is calibrated separately; there is no fitted correction after the electronic sum.</p>'
    if audit and len(audit['model'])==4:
        scores={r['name']:r for r in audit['rows']};models={r['name']:r for r in audit['model']}
        result+=f"<div class=\"note\"><strong>Tested full-projection result.</strong> Tiled 64: R = {scores['Tiled 64']['median_ratio']:.3f}, ΔPPL = {models['Tiled 64']['delta_ppl']:.6f}. Monolithic 576 with 8-bit interfaces: R = {scores['Monolithic 576']['median_ratio']:.3f}, ΔPPL = {models['Monolithic 576']['delta_ppl']:.6f}. The INT4 full-q_proj reference is ΔPPL = {models['INT4 full q_proj']['delta_ppl']:.6f}. Only q_proj is replaced; the rest of the model remains digital.</div>"
    if not mono or not tiled or not mono.get('rows') or not tiled.get('rows'):
        result+='<div class="note">This snapshot contains resource accounting and feasibility controls. The new full-projection compilations are still in progress; no compiled-architecture winner is reported.</div>'
    result+=table(['Resource','Monolithic 576','Tiled 64'],entries)
    result+='<p class="section-note">Plate regions need optically isolated paths; they are not automatically separate substrates or a manufacturable parts list. Broadcast can reduce encoder launches when independent readout and branch energy are supplied. The tiled accuracy assay assumes serial launches, with independent reference jitter on each readout. Clock duration, steering loss and gain-switching time are unmeasured.</p>'
    result+='<p class="section-note">Both paths are assigned 0.02 rad reference-jitter σ. The simulation does not derive that stability from their different mechanical path lengths.</p>'
    result+='<h3>Input/readout control with perfect mathematical transfers.</h3>'
    result+=table(['Ideal transfer width','Simulated encoder realization','R / full INT4'],[(r['tile'],r['device'],f"{r['int4_ratio']:.3f}") for r in oracle['rows']])
    result+='<p class="section-note">These transfers contain the exact weights and no fabrication errors. They establish an I/O accuracy control; no compiled glass or optical efficiency is inferred from this oracle. The 64-channel physical encoder’s errors repeat across input chunks. Every optical tile has independent shot/read noise and ADC quantization before summation.</p>'
    if transfer:
        sharp=next((r for r in transfer['rows'] if r['oversample']==4 and r['condition']=='sharp' and not r['io']),None)
        if sharp:result+=f"<p>Simply enlarging historical full-size masks fails even with ideal construction: R = {sharp['int4_ratio']:.2f}. Reproducing those same masks at their original geometry matches the stored complex transfer exactly. The enlarged geometry therefore needs a new compilation.</p>"
    preview=load('projection_stripe_preview.json')
    if preview:
        result+=f"<h3>Prespecified intermediate check.</h3><p>The first 64 output rows, spanning all 576 inputs through nine compiled tiles, have R = {preview['subset_ratio']:.3f} against the same rows of the full INT4 matrix. Their error alone gives a lower bound R ≥ {preview['full_R_lower_bound']:.3f} for the full projection. This is a partial-output preview and cannot establish a full-projection pass.</p>"
    comparisons=[]
    for label,study in [('Monolithic 576',mono),('Tiled 64',tiled)]:
        if not study:continue
        for r in study['rows']:
            if r['io'] and (r.get('condition','constructed')=='constructed'):
                comparisons.append((label,r['oversample'],r['device'],r['int4_ratio']))
    if comparisons:
        budget_rows=[]
        for label,study in [('Monolithic 576',mono),('Tiled 64',tiled)]:
            if not study:continue
            for io in [False,True]:
                points=[r['int4_ratio'] for r in study['rows'] if r['oversample']==4 and r['io']==io and r.get('condition','constructed')=='constructed']
                if points:budget_rows.append((label,'Construction only' if not io else 'Construction + input/readout',f'{np.median(points):.3f}',f'{max(points):.3f}'))
        result+=table(['Architecture','Error sources','Median R (four assemblies)','Largest sampled R'],budget_rows)
        F,ax=plt.subplots(figsize=(6.4,4.1),layout='constrained')
        for i,label in enumerate(['Monolithic 576','Tiled 64']):
            for os,marker,offset in [(4,'o',-.08),(8,'x',.08)]:
                points=[r for r in comparisons if r[0]==label and r[1]==os]
                if points:ax.scatter([i+offset]*len(points),[r[3] for r in points],marker=marker,color=['#bc5c00','#007e73'][i],label=f'{label} / grid {os}')
        ax.axhline(1,color='#233332',ls='--');ax.set_xticks([0,1],['Monolithic 576','Tiled 64']);ax.set_xlim(-.5,1.5)
        ax.set_ylabel('Full-projection output error / INT4 error');ax.set_title('Compiled glass + construction + 8-bit I/O');ax.legend(fontsize=8)
        F.savefig(plots/'projection-comparison.png');F.savefig(plots/'projection-comparison.svg');plt.close(F)
        result+='<div class="plots">'+image('projection-comparison','Reference-solver evaluation of the complete projection. Four sampled assemblies on grid 4; monolith has one grid-8 check. Samples are descriptive, not production-yield statistics.')+'</div>'
        result+=table(['Architecture','Samples / feature','Assembly','R'],[(r[0],r[1],r[2],f'{r[3]:.3f}') for r in comparisons])
    if mono or tiled:
        result+='<p class="section-note">Compiler budgets differ: the monolith uses 2,000 + 200 steps with batches 16 / 8; each small tile uses 3,000 + 600 steps with batches 32 / 16. The tiled compiler trains at the broader C1 construction profile; the monolith trains at its target physical errors. This compares tested implementations under stated budgets, not the best possible result for either architecture. Narrow-edge training quadrature and batched wave/gradient calculations are cross-checked against the original solver; final transfers use its reference cell model.</p>'
    windows=[load('projection_window_'+kind+'.json') for kind in ['mono','tiled']]
    if all(windows):
        result+='<h3>Computational-window control.</h3><p>The same assembly-0 masks and device errors are evaluated at grid 4 with padding doubled from 2 to 4. No masks are retrained. This checks a different numerical issue from sample-spacing refinement.</p>'
        result+=table(['Architecture','Padding','R'],[(r['kind'],r['pad_factor'],f"{r['int4_ratio']:.3f}") for r in windows])
    if audit and len(audit['model'])==4:
        result+='<h3>Whole-projection integration, without a digital weight complement.</h3><p>All 331,776 q_proj weights now use the chosen optical transfer or tile assembly. The other six projections and the rest of the decoder remain digital. Calibration stays frozen on the additional 4,096 validation vectors and the full WikiText-2 test run.</p>'
        result+=table(['Architecture','R on additional inputs','Signal-only source energy floor / calibration vector','Detected power in read quadrature'],[(r['name'],f"{r['median_ratio']:.3f}",f"{r['signal_source_joule_per_calibration_vector_floor']*1e9:.3f} nJ",f"{100*r['detected_quadrature_fraction']:.1f}%") for r in audit['rows']])
        result+=table(['Model path','Perplexity','ΔPPL','Matches INT4 full q_proj'],[(r['name'],f"{r['ppl']:.6f}",f"{r['delta_ppl']:.6f}",str(r.get('matches_int4_q_proj_ppl','Reference'))) for r in audit['model']])
        result+='<p class="section-note">Source energy excludes LO, routing/encoder loss, wall efficiency and electronics. It assumes route-specific calibrated photon normalization. Additional validation positions were previously used to audit one C1 tile but never to optimize these full-projection masks. One chosen assembly is used per model path; no model-level tail guarantee is established.</p>'
    analog=load('projection_analog.json')
    envelopes=[load('projection_envelope_'+kind+'.json') for kind in ['mono','tiled']]
    if any(envelopes):
        result+='<h3>Precision and photon budget on frozen masks.</h3><p>One assembly per architecture, with calibration refitted only on training vectors when input precision changes. ADC range remains 8× calibration RMS. Photon count changes the exposure/noise budget with known receiver normalization; no hardware clock rate is inferred. These are operating-point explorations on the additional validation inputs.</p>'
        choices=[]
        for envelope in envelopes:
            if not envelope:continue
            for bits in [8,10]:
                for adc in [8,10]:
                    points=[r for r in envelope['rows'] if r['input_bits']==bits and r['adc_bits']==adc]
                    passing=next((r for i,r in enumerate(points) if all(v['passes'] for v in points[i:])),None)
                    choices.append((envelope['architecture'],bits,adc,passing['photons'] if passing else 'None through 10,000',f"{passing['int4_ratio']:.3f}" if passing else 'FAIL'))
        result+=table(['Architecture','Input bits','ADC bits','First sampled photon budget passing with higher samples passing','R'],choices)
    variants=[load(n) for n in ['projection_model_variant.json','projection_model_variant_adc10.json']]
    if any(variants):
        result+='<p>The frozen monolith is also evaluated through the complete q_proj at two higher-precision interface modes selected from the validation matrix sweep. Neither changes the masks. Both retain 1,000 photons per output.</p>'
        result+=table(['Monolith input / ADC bits','Perplexity','ΔPPL','Matches INT4 full q_proj'],[(f"{v['input_bits']} / {v['adc_bits']}",f"{v['ppl']:.6f}",f"{v['delta_ppl']:.6f}",str(v['matches_int4_q_proj_ppl'])) for v in variants if v])
    if analog:
        result+='<h3>Separate readout hypothesis: accumulate before the ADC.</h3><p>The same frozen tiled transfers are read with shot/read noise on all 81 optical measurements. Calibrated per-route gain is assumed available before a finite-range analog integrator. Every partial sum can saturate; only the final sum is digitized. Scalar ADC conversions fall from 5,184 to 576, while detector samples and optical launch count stay unchanged.</p>'
        result+=table(['Integrator noise σ / final-output calibration RMS, per addition','R on additional inputs','Partial-sum saturation fraction'],[(f"{100*r['integrator_noise_rms_fraction']:.1f}%",f"{r['int4_ratio']:.3f}",f"{100*r['partial_saturation_fraction']:.4f}%") for r in analog['rows']])
        result+='<p class="section-note">This is a component hypothesis, not validated analog hardware. Gain-switching speed, integrator noise, energy and reference stability need characterization. The experiment retains per-measurement shot/read noise; placing all detector noise after the sum would be a different and optimistic model.</p>'
    result+='<pre>./scripts/wsl python scripts/projection_feasibility.py --mode oracle\n./scripts/wsl python scripts/compile_projection_tiles.py --group 27 --steps 3000 --refine 600 --draws 4\n./scripts/wsl python scripts/compile_projection_monolith.py --steps 2000 --refine 200 --draws 4\n./scripts/wsl python scripts/audit_full_projection.py</pre></section>'
    return result

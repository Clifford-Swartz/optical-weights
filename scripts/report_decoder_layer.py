"""Evidence-labeled full decoder-layer section for the existing phone report."""
import json
import matplotlib.pyplot as plt


def decoder_section(root,out,plots,image,table):
    load=lambda n:json.loads((out/n).read_text()) if (out/n).exists() else None
    inventory=load('layer_inventory.json');frontend=load('layer_frontend_controls.json');compiled=load('layer_compiled.json');audit=load('layer_audit_os8.json')
    if inventory is None:return ''
    r=inventory['resources']
    result='<section id="decoder-layer"><h2>One complete decoder layer.</h2><p>The next scale test covers all seven static projections of SmolLM2 layer 15: q, k, v, o, gate, up and down. Attention, normalization, nonlinearities and the rest of the model remain electronic. Every compiled tile has its own noisy readout before electronic summation.</p>'
    if audit and len(audit['model_rows'])>=4:
        model=audit['model_rows'][3];ref=audit['model_rows'][1]
        count=sum(x['passes'] for x in audit['matrix_rows']);verdict='PASS' if model['matches_layer_int4'] and count==7 else 'FAIL'
        result+=f'<div class="note"><strong>Primary 8-bit receiver joint gate: {verdict}.</strong> {count}/7 projection matrix gates pass; model gate: {"PASS" if model["matches_layer_int4"] else "FAIL"}. Optical layer ΔPPL = {model["delta_ppl"]:.6f}; same-layer INT4-RTN g128 ΔPPL = {ref["delta_ppl"]:.6f}. All {r["weights"]:,} weights use compiled optical transfers. There is no digital weight complement or fitted post-sum correction. This is a simulation of one sampled assembly.</div>'
    elif compiled:
        result+=f'<div class="note"><strong>Compilation in progress.</strong> {compiled["completed_tiles"]} of 783 additional masks are compiled, beyond the 81 existing q_proj tiles. Full-layer glass accuracy is not yet established.</div>'
    else:
        result+='<div class="note"><strong>Interface feasibility control completed.</strong> The six new projections still use ideal mathematical transfers in the control below. Full-layer compiled-glass accuracy is not yet established.</div>'
    entries=[]
    for name,(m,n) in inventory['shapes'].items():entries.append((name,f'{m} × {n}',m*n//4096,n//64))
    result+=table(['Projection','Output × input','64 × 64 tiles','Partial results per output group'],entries)
    result+=table(['Layer resource','Count'],[
        ('Fixed optical tiles / serial measurements',r['tiles']),('Plate regions, four per tile',f'{r["plate_regions"]:,}'),
        ('Etched phase features',f'{r["phase_features"]:,}'),('Scalar detector results and ADC values',f'{r["scalar_detector_results"]:,}'),
        ('Post-readout scalar gain multiplications',f'{r["post_readout_gain_multiplications"]:,}'),('Electronic additions',f'{r["digital_additions"]:,}'),
        ('Encoder modes if shared across the layer',r['physical_encoder_modes_if_shared']),
        ('Distinct input scalars with ideal holding/reuse',f'{r["distinct_activation_scalars_with_input_reuse"]:,}')])
    result+='<p class="section-note">The selected glass geometry has 15.04 µm phase features, 0.963 mm active width and 77.0 mm summed gaps per stack. Plate regions are optical paths, not a manufacturable substrate or parts count. A shared encoder requires a suitable routing system; no useful steering speed, phase stability or loss has been measured.</p>'
    if frontend:
        result+='<h3>Full-layer input and readout control.</h3>'
        result+=table(['Model path','Perplexity','ΔPPL'],[(x['name'],f'{x["ppl"]:.6f}',f'{x["delta_ppl"]:.6f}') for x in frontend['rows']])
        result+='<p class="section-note">The ideal transfers contain the exact real weights, normalized to passive matrices. They include 8-bit signed input and ADC, calibrated ADC headroom, 1,000 mean detected signal photons per mode, shared static encoder errors and independent readout noise. They contain no glass errors except in the explicitly compiled-q control. Passing this control establishes available I/O margin, not a compiled optical layer.</p>'
    attention=load('layer_attention_preview.json')
    if attention and len(attention['model_rows'])==3:
        result+='<h3>Integrated compiled-attention checkpoint.</h3><p>All 216 tiles of q_proj, k_proj, v_proj and o_proj are compiled, covering 884,736 weights. All four attention projections run together with construction and 8-bit input/readout errors. Gate, up and down remain digital in this checkpoint; this is not yet the complete decoder-layer result.</p>'
        result+=table(['Attention checkpoint','Perplexity','ΔPPL'],[(x['name'],f'{x["ppl"]:.6f}',f'{x["delta_ppl"]:.6f}') for x in attention['model_rows']])
    stripe=load('layer_down_stripe_preview.json')
    if stripe:
        result+='<h3>First feed-forward output stripe: 24-way accumulation.</h3><p>The prespecified first 64 down_proj outputs span all 1,536 input channels through 24 separately detected optical tiles. Each tile retains its own factory calibration and readout noise before summation. These are training-tune inputs, not a full-projection or model acceptance result.</p>'
        result+=table(['Stripe operating point','Error / same-row full-projection INT4 error'],[(x['name'],f'{x["int4_ratio"]:.3f}') for x in stripe['rows']])
    pilot=load('layer_pilot_diagnosis.json');receiver=load('layer_receiver_controls.json')
    if pilot:
        worst=max(pilot['rows'],key=lambda x:x['glass_io_ratio'])
        result+=f'<h3>Training-only compiler and receiver pilot.</h3><p>Twenty-one tiles cover the largest target energy, median target energy and highest input-covariance rank in each projection. With the shorter 1,500 + 300-step compiler, 17 of 21 have local R ≤ 1. The worst sampled tile is {worst["name"]}, id {worst["tile_id"]}: glass + construction R = {worst["constructed_glass_ratio"]:.3f}, ideal-transfer input/readout R = {worst["ideal_io_ratio"]:.3f}, combined R = {worst["glass_io_ratio"]:.3f}. Clipping explains most of this local miss. Local tile ratios do not determine the final projection ratio after accumulation.</p>'
    if receiver:
        choices=[(8,8),(8,16),(10,16),(10,32),(12,32)]
        receiver_rows=[]
        for name in inventory['shapes']:
            values=[]
            for bits,clip in choices:
                row=next(x for x in receiver['rows'] if x['name']==name and x['adc_bits']==bits and x['adc_clip_rms']==clip)
                values.append(f'{row["int4_ratio"]:.3f}')
            receiver_rows.append((name,*values))
        result+=table(['Ideal-transfer full-projection R','ADC 8 / range 8','ADC 8 / range 16','ADC 10 / range 16','ADC 10 / range 32','ADC 12 / range 32'],receiver_rows)
        result+='<p class="section-note">Ranges are half-ranges in calibration RMS. These controls use only training-tune inputs, held apart from optimization and factory calibration. They show the input/readout error floor; they do not contain newly compiled glass errors. Simply doubling range with an 8-bit ADC can worsen quantization. The 10-bit / range-16 option was chosen before the complete compiled-layer test existed.</p>'
    packing=load('layer_packing_pilot.json')
    if packing:
        result+='<h3>Construction lever: shared-plate module size.</h3><p>A rotation about the center of a large plate translates its outer tile regions. The pilot applies that rigid-body coordinate transform to the same 21 frozen masks, retaining isolated local propagation. This is not joint propagation through a packed plate.</p>'
        points=[x for x in packing['case_summaries'] if x['rotation_bound_mrad']==.25]
        ordered=sorted(points,key=lambda x:x['module_side_tiles']);entries=[]
        for x in ordered:
            side=x['module_side_tiles'];modules=1 if side==30 else (864+side*side-1)//(side*side)
            label='30 × 29 whole-layer sheet' if side==30 else f'{side} × {side} tiles / module'
            entries.append((label,modules,4*modules,f'{x["largest_layout_shift_axis_um"]:.3f}',f'{x["median_receiver_ratio"]:.3f}',f'{x["local_passes"]} / 21'))
        result+=table(['Grouping','Stacks','Four-plate substrate pieces, geometric count','Largest layout translation / axis, µm','Median local R','Local passes'],entries)
        fig,ax=plt.subplots(figsize=(6.5,4),layout='constrained')
        ax.bar(['2 × 2','4 × 4','8 × 8','30 × 29'],[x['median_receiver_ratio'] for x in ordered],color=['#007e73','#007e73','#759ab6','#bc5c00'])
        ax.axhline(1,color='#233332',ls='--');ax.set_xlabel('Tiles sharing a plate stack');ax.set_ylabel('Median local tile error / INT4 error')
        fig.savefig(plots/'decoder-packing.png');fig.savefig(plots/'decoder-packing.svg');plt.close(fig)
        result+='<div class="plots">'+image('decoder-packing','Training-tune pilot; 21 selected masks, one shared alignment realization, 0.25 mrad rotation bound, 10-bit ADC / 16× RMS range. Tile pitch is twice the active-region width. Geometric counts exclude routing, readout, baffles and assembly hardware.')+'</div>'
        result+='<p class="section-note">At zero shared-sheet rotation the same pilot has median local R = 0.811. The 30×29-sheet control gives R = 2.361 at the 0.25 mrad rotation bound; reducing the bound to 0.025 mrad gives R = 0.853. The 4×4-module control gives R = 0.850 at 0.25 mrad. These local ratios cannot establish full-layer accuracy or manufacturing yield. Each case refits only its factory scalar gains on training calibration vectors. Adjacent-region crosstalk, optical isolation and real steering geometry remain unmodeled.</p>'
    joint=[json.loads(p.read_text()) for p in sorted(out.glob('layer_joint_*.json'))]
    if joint:
        result+='<h3>Joint propagation through a 2×2 array.</h3><p>Four existing q_proj masks share the free-space planes. Opaque gaps separate their active regions at the four mask planes; there are no inter-plane baffles. Each active tile is also propagated alone on the same larger computational window. This isolates the change caused by opening neighboring paths.</p>'
        entries=[]
        for item in joint:
            s=item.get('specification',item);grid=s['oversample'];gap=s.get('gap_phase_pixels',64)*.01504;pad=s['pad_factor']
            values=[r['joint_array_ratio'] for r in item['rows']]
            entries.append((grid,f'{gap:.3f}',pad,f'{min(values):.3f}–{max(values):.3f}',f'{100*item["off_diagonal_mode_power_over_diagonal_mode_power"]:.5f}%'))
        result+=table(['Samples / feature','Gap between active regions, mm','Padding','Local serial R range, four masks','Neighbor-mode power / intended-mode power'],entries)
        coarse=[x for x in joint if x.get('specification',{}).get('oversample')==4 and x['specification']['pad_factor']==2]
        if len(coarse)==3:
            coarse.sort(key=lambda x:x['physical_gap_mm']);fig,axes=plt.subplots(1,2,figsize=(8,3.6),layout='constrained')
            gaps=[x['physical_gap_mm'] for x in coarse]
            axes[0].plot(gaps,[max(r['joint_array_ratio'] for r in x['rows']) for x in coarse],'-o',color='#007e73',label='Largest serial R, grid 4')
            axes[0].axhline(1,color='#233332',ls='--');axes[0].set_ylabel('Local output error / INT4 error');axes[0].legend(fontsize=8)
            axes[1].semilogy(gaps,[100*x['off_diagonal_mode_power_over_diagonal_mode_power'] for x in coarse],'-o',color='#bc5c00')
            fine=next((x for x in joint if x.get('oversample')==16),None)
            if fine:
                axes[0].scatter([.96256],[max(r['joint_array_ratio'] for r in fine['rows'])],marker='x',color='#233332')
                axes[1].scatter([.96256],[100*fine['off_diagonal_mode_power_over_diagonal_mode_power']],marker='x',color='#233332')
            axes[1].set_ylabel('Neighbor / intended power (%)')
            for ax in axes:ax.set_xlabel('Gap between active regions, mm')
            fig.savefig(plots/'decoder-joint-array.png');fig.savefig(plots/'decoder-joint-array.svg');plt.close(fig)
            result+='<div class="plots">'+image('decoder-joint-array','Grid-4 spacing screen; crosses show grid 16 at 0.963 mm spacing. Four frozen masks, training-tune inputs, factory scalar calibration and no detector or random construction noise. Touching-region boundary etch physics is not solved.')+'</div>'
        result+='<p class="section-note">At 0.963 mm gaps, grid-16 serial R spans 0.611–0.796, and grid-8 to grid-16 changes each ratio by less than 0.001. Neighbor-mode power is 0.207% of intended-mode power on grid 16. A grid-4 doubled-window control also passes. Only source tile 0 has a grid-16 alone-path recomputation; its diagonal complex-transfer change from opening neighbors is 0.341%. These are four-mask screening controls. The leakage metric assumes equally energized orthonormal input modes and does not establish quality for coherent parallel broadcast. Shared-sheet alignment errors and array crosstalk have not been combined in a complete-layer candidate.</p>'
    if audit:
        result+='<h3>Compiled masks, construction and electronic accumulation.</h3>'
        result+=table(['Projection','Construction-only R','Construction + I/O R','Matrix gate'],[(x['name'],f'{x["construction_only_ratio"]:.3f}',f'{x["median_ratio"]:.3f}','PASS' if x['passes'] else 'FAIL') for x in audit['matrix_rows']])
        if audit['matrix_rows']:
            fig,ax=plt.subplots(figsize=(7,4.2),layout='constrained');rows=audit['matrix_rows'];xs=list(range(len(rows)))
            ax.bar([x-.19 for x in xs],[x['construction_only_ratio'] for x in rows],.36,label='Glass + construction',color='#759ab6')
            ax.bar([x+.19 for x in xs],[x['median_ratio'] for x in rows],.36,label='+ input/readout',color='#007e73')
            ax.axhline(1,color='#233332',ls='--');ax.set_xticks(xs,[x['name'].replace('_proj','') for x in rows]);ax.set_ylabel('Full-projection error / INT4 error');ax.legend(fontsize=9)
            fig.savefig(plots/'decoder-matrix.png');fig.savefig(plots/'decoder-matrix.svg');plt.close(fig)
            result+='<div class="plots">'+image('decoder-matrix','Reference solver at eight samples per phase feature. Full projection errors after summing all separately detected tiles. I/O values are medians of four dynamic-noise repetitions on one assembly.')+'</div>'
        result+=table(['Full-model path, layer 15 replaced','Perplexity','ΔPPL','Same-layer INT4 gate'],[(x['name'],f'{x["ppl"]:.6f}',f'{x["delta_ppl"]:.6f}',str(x.get('matches_layer_int4','Reference'))) for x in audit['model_rows']])
        if len(audit['model_rows'])>=4:
            rows=audit['model_rows'][1:4];fig,ax=plt.subplots(figsize=(6.4,3.8),layout='constrained')
            ax.bar(['INT4 layer','Glass + construction','Glass + construction\n+ input/readout'],[x['delta_ppl'] for x in rows],color=['#59656b','#759ab6','#007e73'])
            ax.axhline(rows[0]['delta_ppl'],color='#233332',ls='--');ax.set_ylabel('Perplexity increase over original');ax.set_title('All seven projections in one decoder layer')
            fig.savefig(plots/'decoder-model.png');fig.savefig(plots/'decoder-model.svg');plt.close(fig)
            result+='<div class="plots">'+image('decoder-model','Full WikiText-2 test: 303,831 predicted tokens in 297 nonoverlapping windows of 1,024 tokens. Gains, ADC ranges and photon normalization remain frozen on training calibration vectors.')+'</div>'
        energy=sum(x['signal_source_joule_per_calibration_vector_floor'] for x in audit['power'].values())
        result+=f'<p>Signal-only source energy floor for the seven projections: {energy*1e9:.2f} nJ per calibration-vector layer traversal. This excludes reference light, encoding and routing loss, wall efficiency, switching and electronics. It is neither measured energy nor token energy for a complete model.</p>'
        phase_nm=next(iter(audit['power'].values())).get('reference_jitter_equivalent_differential_path_sigma_nm')
        if phase_nm is not None:
            result+=f'<p class="section-note">The assigned 0.02 rad reference jitter corresponds to {phase_nm:.2f} nm RMS equivalent differential optical-path jitter at 940 nm. The simulation assigns this phase stability; it does not model a feedback system or derive stability from the physical path length.</p>'
    if compiled:
        s=compiled['specification'];result+=f'<p class="section-note">The 783 new tiles use {s["steps"]:,} coarse and {s["refine"]:,} fine optimization steps, batches {s["batch"]} and {s["refine_batch"]}, with the broader C1 construction training profile. The 81 reused q_proj masks retain their earlier 3,000 + 600-step protocol. Final transfers use the original reference cell model. One laser wavelength and etch-level calibration draw are shared across the layer, with independent per-tile geometry and pixel errors.</p>'
    variant=load('layer_receiver_variant.json')
    if variant and len(variant['model_rows'])==3:
        result+='<h3>Receiver option on the same frozen glass.</h3><p>Input stays at 8 bits and mean detected signal photons stay at 1,000 per mode-read. ADC precision changes to 10 bits and its calibrated half-range to 16× RMS. Masks are unchanged; gain and photon calibration use only the original training calibration vectors.</p>'
        result+=table(['Projection','R with 10-bit receiver','Matrix gate'],[(x['name'],f'{x["median_ratio"]:.3f}','PASS' if x['passes'] else 'FAIL') for x in variant['matrix_rows']])
        result+=table(['Dynamic-noise repetition','Perplexity','ΔPPL','Same-layer INT4 gate'],[(x['dynamic_repeat'],f'{x["ppl"]:.6f}',f'{x["delta_ppl"]:.6f}','PASS' if x['matches_layer_int4'] else 'FAIL') for x in variant['model_rows']])
        result+='<p class="section-note">Three dynamic-noise repetitions reuse one sampled assembly. They do not sample manufacturing yield, route drift, encoder implementations or a whole-model optical conversion. Receiver power, bandwidth and saturation remain unmeasured.</p>'
    envelope=load('layer_operating_envelope.json')
    if envelope and len(envelope['rows'])==9:
        result+='<h3>Photon and phase margins on frozen masks.</h3><p>These exploratory controls vary one parameter at a time around 1,000 mean detected signal photons per mode and 0.02 rad reference jitter. The receiver is the 10-bit / range-16 option; input remains 8-bit. No masks, gains or input encodings are refitted.</p>'
        result+=table(['Photons / mode-read','Reference jitter σ, rad','Largest projection R','ΔPPL','All seven matrix gates','Model gate'],[
            (x['photons'],x['reference_jitter_rad'],f'{max(x["matrix_ratios"].values()):.3f}',f'{x["delta_ppl"]:.6f}',
             'PASS' if x['all_matrix_gates_pass'] else 'FAIL','PASS' if x['matches_layer_int4'] else 'FAIL') for x in envelope['rows']])
        fig,axes=plt.subplots(1,2,figsize=(8,3.8),layout='constrained')
        limit=envelope['int4_layer_ppl']-envelope['baseline_ppl']
        for ax,parameter,select,label in [
            (axes[0],'photons',lambda x:x['reference_jitter_rad']==.02,'Mean detected signal photons / mode'),
            (axes[1],'reference_jitter_rad',lambda x:x['photons']==1000,'Assigned reference-jitter σ (rad)')]:
            points=sorted([x for x in envelope['rows'] if select(x)],key=lambda x:x[parameter])
            ax.plot([x[parameter] for x in points],[x['delta_ppl'] for x in points],'-o',color='#007e73')
            ax.axhline(limit,color='#233332',ls='--');ax.set_xlabel(label);ax.set_ylabel('Perplexity increase over original')
        axes[0].set_xscale('log')
        fig.savefig(plots/'decoder-envelope.png');fig.savefig(plots/'decoder-envelope.svg');plt.close(fig)
        result+='<div class="plots">'+image('decoder-envelope','Exploratory operating points, one assembly and one dynamic-noise repetition per point. The nominal point reuses receiver-option repetition 0 with identical RNG seeds. The dotted line is the same-layer INT4 model limit.')+'</div>'
        result+='<p class="section-note">Known receiver normalization is assumed to maintain normalized ADC headroom when signal exposure changes. This is not a measured gain-switching capability, laser power, clock rate or exposure time. Photon and phase axes are separate controls; low-photon/high-jitter combinations are untested. The same test corpus is reused for operating exploration, so these points are not a fresh independent acceptance test.</p>'
        result+='<p>The first sampled joint pass is 100 photons per mode at 0.02 rad jitter; its largest projection R is 0.984, leaving little margin in this one trial. At 1,000 photons, 0.1 rad jitter passes both gates, while 0.2 rad passes the model gate and misses a matrix gate. The frozen qualified bundle retains the 1,000-photon operating point.</p>'
    result+='<p class="section-note">The gate compares against INT4 round-to-nearest, g128; it does not establish equivalence to the best practical 4-bit method. One layer and one assembly cannot establish accuracy after every model layer is replaced. The optical runtime assumes coherent signed-field encoding, per-vector physical normalization, thin masks and stable reference light; no hardware measurements, useful clock or wall-power claim is made.</p></section>'
    package=load('layer_package.json');verified=load('layer_package_validation.json')
    if package:
        text=f'<h3>Frozen L1 candidate bundle.</h3><p>The local archive contains all 864 four-plate phase maps, evaluated complex transfers, encoder errors, factory calibration and a CPU projection demo that needs NumPy and PyTorch. Archive size: {package["bytes"]/2**20:.1f} MiB. Projection replays need no model download. A host decoder must provide attention, normalization and nonlinearities.</p>'
        if verified:text+=f'<p>Archive hashes and CRC pass. All fourteen projection replays (seven projections, two receiver settings) match their saved dynamic-noise assessments; largest R difference {verified["maximum_ratio_difference"]:.2g}.</p>'
        text+='<p class="section-note">The integer phase maps are research artifacts, not a fabrication release or material-specific etch-depth specification.</p>'
        result=result.replace('</section>',text+'</section>')
    return result

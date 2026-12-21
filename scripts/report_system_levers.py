"""Build a standalone phone report and export scientific PNG/SVG figures.

Run in WSL with scripts/wsl python scripts/report_system_levers.py.
All report data are local; there are no external fonts/scripts or analytics.
"""
from __future__ import annotations
import base64
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report_candidate_c1 import candidate_section
from report_projection import projection_section
from report_decoder_layer import decoder_section
from report_shared_module import shared_module_section
from report_source_routing import source_routing_section
from report_packed_layer import packed_layer_section
from report_stack_s3 import stack_section,budget_section

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/system_levers'
PLOTS=OUT/'plots'
COLORS=['#007e73','#bc5c00','#365fc4','#824ab1','#59656b']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.dpi':150,'savefig.dpi':180,'axes.grid':True,'grid.alpha':.16,
                     'svg.fonttype':'none'})


def load(n):return json.loads((OUT/n).read_text(encoding='utf-8-sig'))
def esc(x):return html.escape(str(x))
def ratio_axes(ax):
    ax.axhline(1,color='#233332',ls='--',lw=1,label='Matched INT4')
    ax.axhline(1.5,color='#8a9793',ls=':',lw=1,label='G2 screen')
    ax.set_ylabel('Output error / INT4 error')
def fig():return plt.subplots(figsize=(5.8,3.9),layout='constrained')
def save(fig,name):
    fig.savefig(PLOTS/(name+'.png'));fig.savefig(PLOTS/(name+'.svg'));plt.close(fig)
def image(name,caption):
    b64=base64.b64encode((PLOTS/(name+'.png')).read_bytes()).decode()
    svg=base64.b64encode((PLOTS/(name+'.svg')).read_bytes()).decode()
    return '<figure><a href="data:image/svg+xml;base64,'+svg+'" download="'+name+'.svg"><img src="data:image/png;base64,'+b64+'" alt="'+esc(caption)+'"></a><figcaption>'+esc(caption)+' Tap to save the zoomable SVG.</figcaption></figure>'
def table(headers,rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def plots(f,g,s,layer):
    PLOTS.mkdir(parents=True,exist_ok=True)
    F,ax=fig()
    for i,b in enumerate((6,8,10,12)):
        rows=[r for r in f['adc'] if r['bits']==b and r['range_mode']=='global']
        ax.plot([r['clip_rms'] for r in rows],[r['int4_ratio'] for r in rows],'-o',ms=3,color=COLORS[i],label=f'{b}-bit ADC')
    ratio_axes(ax);ax.set_yscale('log');ax.set_xlabel('ADC half-range / calibration RMS');ax.set_title('Range and resolution are separate levers');ax.legend(fontsize=8,ncol=2);save(F,'adc-range')
    F,ax=fig()
    labels=[];values=[]
    for mode,b,label in [('signed_field',4,'4-bit\nsigned'),('signed_field',6,'6-bit\nsigned'),('signed_field',8,'8-bit\nsigned'),('field',6,'6-bit mag\n+ sign'),('intensity_calibrated',8,'8-bit power\n+ sign')]:
        r=next(r for r in f['encoder'] if r['mode']==mode and r['bits']==b);labels.append(label);values.append(r['int4_ratio'])
    ax.bar(labels,values,color=[COLORS[1],COLORS[1],COLORS[0],COLORS[0],COLORS[1]],width=.62);ratio_axes(ax);ax.set_title('Activation precision is not weight precision');ax.tick_params(axis='x',labelsize=9);save(F,'input-precision')
    F,ax=fig()
    for i,b in enumerate((4,6,8)):
        rows=[r for r in f['hybrid_outliers'] if r['input_bits']==b]
        ax.plot([100*r['digital_mac_fraction'] for r in rows],[r['int4_ratio'] for r in rows],'-o',color=COLORS[i],label=f'{b}-bit signed input',ms=4)
    ratio_axes(ax);ax.set_yscale('log');ax.set_xlabel('Selected columns handled digitally (% of matrix MACs)');ax.set_title('Small digital bypass can protect optical input');ax.legend(fontsize=8);save(F,'outlier-bypass')
    F,ax=fig()
    for i,b in enumerate((4,6,8)):
        rows=[r for r in f['joint_envelope'] if r['input_bits']==b and r['input_phase_sigma_rad']==.02 and r['reference_jitter_rad']==.02]
        ax.plot([r['photons'] for r in rows],[r['median_ratio'] for r in rows],'-o',ms=3,color=COLORS[i],label=f'{b}-bit input, median')
        ax.plot([r['photons'] for r in rows],[r['p95_ratio'] for r in rows],':',color=COLORS[i])
    ratio_axes(ax);ax.set_xscale('log');ax.set_xlabel('Mean detected signal photons / output (calibration)');ax.set_title('More light cannot repair input quantization');ax.legend(fontsize=8);save(F,'joint-noise')
    F,ax=fig()
    for i,mode in enumerate(('variable_physical_field','fixed_carrier_digital_rescale')):
        rows=[r for r in f['normalization_envelope'] if r['input_bits']==8 and r['mode']==mode]
        ax.plot([r['photons'] for r in rows],[r['median_ratio'] for r in rows],'-o',color=COLORS[i],label='Optical amplitude rescales' if i==0 else 'Fixed carrier; digital rescale')
    ratio_axes(ax);ax.set_xscale('log');ax.set_xlabel('Mean detected photons / output (calibration)');ax.set_title('Input normalization changes the readout budget');ax.legend(fontsize=8);save(F,'normalization')
    F,ax=fig()
    for i,matching in enumerate((False,True)):
        rows=[r for r in g['scaling'] if r['quadratic_gaps']==matching]
        ax.plot([r['scale'] for r in rows],[r['int4_ratio'] for r in rows],'-o',color=COLORS[i],label='Fixed propagation gaps' if i==0 else 'Gaps scaled by s²')
    fine=g['refined_scaling_checks'];ax.plot([r['scale'] for r in fine],[r['int4_ratio'] for r in fine],'x',color='black',label='s² case, finer grid')
    ratio_axes(ax);ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16],['1','2','4','8','16']);ax.set_yscale('log');ax.set_xlabel('Transverse enlargement s');ax.set_title('Wider features need a different optical geometry');ax.legend(fontsize=8,ncol=2);save(F,'geometry')
    F,ax=fig()
    for i,which in enumerate(('one','matched','fourfold')):
        rows=[r for r in s['resource_grid'] if r['resources']['input_width']==4096 and r['resources']['rails']==1 and r['resources']['broadcast']==1 and r['resources']['readout_banks']==(1 if which=='one' else r['resources']['encoder_banks']*(4 if which=='fourfold' else 1))]
        # P=1 may satisfy several conditions; resource grid itself has unique resources.
        ax.plot([r['resources']['encoder_banks'] for r in rows],[r['optical_us']/1000 for r in rows],'-o',ms=4,color=COLORS[i],label={'one':'1 readout bank','matched':'Readout banks = encoders','fourfold':'Readout banks = 4 × encoders'}[which])
    ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16,32],['1','2','4','8','16','32']);ax.set_yscale('log');ax.set_xlabel('4096-channel encoder banks');ax.set_ylabel('Optical time / token (ms)');ax.set_title('Input banks only help with enough readout');ax.legend(fontsize=8);save(F,'sharing')
    F,ax=fig()
    scenarios=[(10,10,10,'10 µs serial'),(10,1,1,'10 µs latency, 1 µs intervals'),(10,1,10,'10 µs latency, slow readout')]
    for i,(lat,ei,di,label) in enumerate(scenarios):
        rows=[r for r in s['timing'] if r['resources']['latency_us']==lat and r['resources']['encoder_interval_us']==ei and r['resources']['readout_interval_us']==di and r['resources']['readout_banks']==4*r['resources']['encoder_banks']]
        ax.plot([r['resources']['encoder_banks'] for r in rows],[r['optical_us']/1000 for r in rows],'-o',ms=4,color=COLORS[i],label=label)
    ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16,32],['1','2','4','8','16','32']);ax.set_yscale('log');ax.set_xlabel('Encoder banks (readout banks = 4 × encoders)');ax.set_ylabel('Optical time / token (ms)');ax.set_title('Latency and initiation interval are different');ax.legend(fontsize=8);save(F,'pipeline')
    F,ax=fig()
    rows=f['route_phase'];ax.plot([r['phase_rad']*180/math.pi for r in rows],[r['int4_ratio'] for r in rows],color=COLORS[1],label='Reference unchanged')
    ax.plot([r['phase_rad']*180/math.pi for r in rows],[r['compensated_error']/f['int4_error'] for r in rows],color=COLORS[0],label='Known route phase canceled')
    ratio_axes(ax);ax.set_yscale('log');ax.set_xlabel('Fixed signal / reference phase offset (degrees)');ax.set_title('Route calibration can remove a fixed phase offset');ax.legend(fontsize=8);save(F,'route-phase')
    F,ax=fig()
    rows=layer['results'];labels=[('Ideal\ninput' if r['bits']==0 else f"{r['bits']}-bit\n{100*r['bypass_fraction']:g}% bypass") for r in rows]
    ax.bar(labels,[r['delta_ppl'] for r in rows],color=[COLORS[0] if r['passes_layer_int4'] else COLORS[1] for r in rows],width=.65)
    ax.axhline(layer['int4_delta_ppl'],color='#233332',ls='--',label='INT4 layer benchmark');ax.set_ylabel('Perplexity increase over original model');ax.set_title('One full layer: the hybrid result survives');ax.tick_params(axis='x',labelsize=8);ax.legend(fontsize=8);save(F,'hybrid-layer')


def protocol_cards(plan):
    out=[]
    for p in plan['protocols']:
        bits=['<details class="protocol"><summary><b>'+esc(p['id'])+'</b> '+esc(p['title'])+' <span class="tag">'+esc(p['status'].replace('_',' '))+'</span></summary>',
              '<p>'+esc(p['question'])+'</p><p><strong>Control:</strong> '+esc(p['control'])+'</p>']
        for key in ('equipment','vary','measure'):
            if key in p:bits.append('<p><strong>'+key.title()+':</strong></p><ul>'+''.join('<li>'+esc(x)+'</li>' for x in p[key])+'</ul>')
        bits.append('<p><strong>Acceptance:</strong> '+esc(p['acceptance'])+'</p><p><strong>Record:</strong> '+esc(p['artifact'])+'</p></details>')
        out.append(''.join(bits))
    return ''.join(out)


def buildability_section(study):
    if study is None:return ''
    rows=study['rows']
    if len(rows)!=6:raise ValueError('controlled geometry pilot incomplete')
    names={'original':'Original','large_fixed':'4× pitch / same gaps',
           'large_quadratic':'4× pitch / 16× gaps'}
    display=[]
    for r in rows:
        name=r['condition']['name'];stem=name.replace('_noise_trained','').removesuffix('_clean')
        label=names[stem]+(' / robust training' if r['condition']['noise_aware'] else ' / clean training')
        a=next(x for x in r['noise'] if x['family']=='absolute' and x['severity']==1)
        rel=next(x for x in r['noise'] if x['family']=='relative' and x['severity']==1)
        display.append((label,f"{r['clean']['int4_ratio']:.2f}",f"{a['median_ratio']:.2f} / {a['p95_ratio']:.2f}",
                        f"{a['frozen_gain_median_ratio']:.2f}",f"{rel['median_ratio']:.2f}",f"{100*a['eta_median']:.3f}%",
                        f"{r['fine_first_absolute_device']['int4_ratio']:.2f}"))
    for family in ('absolute','relative'):
        F,ax=plt.subplots(figsize=(6.4,5.0),layout='constrained')
        for r in rows:
            name=r['condition']['name'];stem=name.replace('_noise_trained','').removesuffix('_clean')
            group=list(names).index(stem);aware=r['condition']['noise_aware']
            points=[x for x in r['noise'] if x['family']==family]
            ax.plot([x['severity'] for x in points],[x['median_ratio'] for x in points],
                    '-o' if aware else '--o',color=COLORS[group],ms=3,
                    label=names[stem]+(' / robust' if aware else ' / clean'))
        ax.axhline(1,color='#233332',ls=':',lw=1)
        ax.set_ylabel('Held-out output error / INT4 error');ax.set_xlabel('Construction-error severity (hypothesis multiplier)')
        ax.set_yscale('log');ax.set_title('Equal absolute errors' if family=='absolute' else 'Equal relative errors (stress test)')
        ax.legend(fontsize=7,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.25));save(F,'buildability-'+family)
    spec=study['specification'];profile=rows[0]['physical_training_profile']
    best=next(r for r in rows if r['condition']['name']=='large_quadratic_noise_trained')
    corner=next(x for x in best['noise'] if x['family']=='absolute' and x['severity']==1)
    stress=next(x for x in best['noise'] if x['family']=='relative' and x['severity']==1)
    return f'''<section id="software-tests"><h2>Six controlled construction experiments — now run.</h2>
<p>Same real 32×32 matrix block, four plates, sixteen etch levels and equal optimization budgets. Three geometries × two training policies. Each design sees 1,024 held-out activation vectors and eight fresh simulated devices per error setting. A separate set of 1,024 vectors remains reserved for confirmation.</p>
<p>Clean training optimizes an ideal plate stack. Robust training includes fabrication and alignment errors during optimization. It learns the absolute-error family at severity 1; equal-relative-error evaluation is a different, harder stress test for enlarged geometry.</p>
<div class="plots">{image('buildability-absolute','One compile seed per design. Curves show medians of eight devices; gains are fitted per device on separate calibration vectors and then frozen.')}{image('buildability-relative','Relative errors hold pixel fractions and gap percentages fixed, so larger geometry receives larger physical errors. This is not the distribution used for robust training.')}</div>
{table(['Design / training','Ideal sharp R','Absolute errors: median / p95 R','Same errors, nominal gain frozen R','Relative errors: median R','Signal-mode efficiency','Finer-grid first noisy device R'],display)}
<p class="section-note">R ≤ 1 matches the same block’s INT4 baseline. The p95 is descriptive, not a yield estimate. “Ideal sharp” removes edge rounding too: a robust design trained for rounded edges can intentionally compensate that process, so this column is diagnostic. Efficiency is optical energy in the modeled detected modes, before electronic gain.</p>
<p><strong>Pilot result:</strong> the enlarged, longer, robustly trained stack comes closest at median R = {corner['median_ratio']:.2f} and descriptive p95 = {corner['p95_ratio']:.2f} under the absolute-error hypothesis. It still misses the R ≤ 1 target. This assumes one calibration gain fitted for each simulated device; retaining its ideal-device gain instead gives R = {corner['frozen_gain_median_ratio']:.2f}. Calibration is a design lever. At the same relative errors the median is {stress['median_ratio']:.2f}, so physical error control matters.</p>
<p>Severity 1 in the absolute family means lateral shift bounded by {profile['shift_bound_um']:.2f} µm, edge smoothing σ = {profile['edge_sigma_um']:.3f} µm, spacing error bounded by {profile['gap_bound_um']:.2f} µm per gap, etch phase σ = {profile['etch_phase_sigma_rad']:.2f} rad, level offset bounded by {profile['level_offset_bound_rad']:.2f} rad, rotation bounded by {profile['rotation_bound_mrad']:.1f} mrad and wavelength drift bounded by {profile['wavelength_bound_nm']:.1f} nm. These are test hypotheses, not measured process capabilities. Phase and rotation errors do not shrink when pitch increases.</p>
<p>Training refines from 2 to 4 grid samples per feature; the same plates are checked at 8. The short enlarged design changes substantially on the finer grid, so its numerical accuracy is unresolved. This pilot isolates construction: encoder precision, ADC and photon noise are excluded.</p>
<p><strong>Next gate:</strong> repeat promising cases with independent compile seeds and fresh devices, confirm on the reserved inputs at finer resolution, then increase matrix size. Only after that combine input, detector and photon errors and repeat the full-layer language-model check.</p>
<pre>./scripts/wsl env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/test_geometry_buildability.py --preset pilot\n./scripts/wsl env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/test_geometry_buildability.py --preset confirm</pre></section>'''


def construction_section(study,confirmation):
    if study is None:return ''
    summaries=[]
    labels={r['factor']:(r['label'],r['unit']) for r in study['rows']}
    for bracket in study['brackets']:
        factor=bracket['factor'];label,unit=labels[factor]
        if bracket['kind']=='sampled_process_window':
            passed=', '.join(f'{x:.3g}' for x in bracket['tested_passing_values'])+' '+unit
            failed='Process-mean sweep; no interpolation'
        else:
            passed=f"{bracket['largest_tested_pass']:.3g} {unit}" if bracket['nominal_passes'] else 'None'
            failed='Limit not reached' if bracket['censored'] else f"{bracket['first_tested_failure']:.3g} {unit}"
        summaries.append((label,passed,failed))
    factors=['etch_sigma','level_offset','shift_px','combined']
    factor_images=[]
    for factor in factors:
        F,ax=fig()
        for split,color,style in [('screen',COLORS[0],'-o'),('confirmation',COLORS[1],'--s')]:
            pts=sorted((r for r in study['rows'] if r['factor']==factor and r['split']==split),key=lambda r:r['magnitude'])
            ax.plot([r['magnitude'] for r in pts],[r['p95_ratio'] for r in pts],style,color=color,ms=3,
                    label='Screen / grid 4' if split=='screen' else 'Reserved / grid 8')
        ax.axhline(1,color='#233332',ls=':',lw=1);ax.set_title(labels[factor][0])
        ax.set_xlabel(labels[factor][1]);ax.set_ylabel('Descriptive p95 / INT4')
        ax.set_yscale('log');ax.legend(fontsize=8)
        save(F,'tolerance-'+factor)
        factor_images.append(image('tolerance-'+factor,'Expected edge shape stays fixed. Sixteen devices per random setting; descriptive p95 is not a statistical yield bound.'))
    comp=[r for r in study['rows'] if r['factor']=='combined' and r['split']=='confirmation']
    comp_table=table(['Random-error multiplier','Median R','Descriptive p95 R','Nominal-gain-frozen median R'],
                     [(r['multiplier'],f"{r['median_ratio']:.3f}",f"{r['p95_ratio']:.3f}",f"{r['frozen_gain_median_ratio']:.3f}") for r in comp])
    half=next(r for r in comp if r['multiplier']==.5)
    output=f'''<section id="tolerances"><h2>Construction tolerances, isolated and checked.</h2>
<p>The chosen 32×32 robust design is frozen. Its expected edge smoothing stays at 0.376 µm while each random error varies independently. Factory calibration fits one gain per simulated device on 256 training vectors. The screen uses 1,024 validation vectors on grid 4; confirmation uses the previously reserved 1,024 vectors, fresh device seeds and grid 8.</p>
<div class="plots">{''.join(factor_images)}</div>
{table(['Isolated source','Largest tested passing magnitude','First tested failure / limit'],summaries)}
<p class="section-note">These are coarse sampled brackets from the screen, not exact tolerances. All other random sources are zero in each isolated sweep. Passing individual limits cannot be added into a simultaneous construction specification. Edge smoothing varies the process mean around which the design was trained; zero smoothing is not its nominal manufactured device. Wavelength results exclude interferometer path/reference drift under the solver’s carrier convention.</p>
<h3>The combined error budget is tighter.</h3>{comp_table}
<p>The half-strength random-error bundle reaches median R = {half['median_ratio']:.3f} and descriptive p95 R = {half['p95_ratio']:.3f} on reserved inputs at finer resolution. It holds edge smoothing fixed and means ±0.47 µm lateral shift per plate axis, etch phase σ = 0.025 rad, etch-level offsets ±0.025 rad, gap errors ±1.20 µm, rotation ±0.25 mrad and wavelength drift ±0.05 nm. This small-block result leaves little room for encoder or detector errors.</p>
<pre>./scripts/wsl env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/study_construction_tolerances.py --draws 16</pre>'''
    if confirmation:
        rows=confirmation['rows'];draws=confirmation['specification']['draws'];n=confirmation['specification']['n']
        footprint=rows[0]['geometry'] if rows else None
        comparison=[]
        for r in rows:
            for e in r['evaluations']:
                if e['oversample']==8:
                    comparison.append((r['seed'],'Robust' if r['noise_aware'] else 'Clean',e['multiplier'],
                                       f"{e['median_ratio']:.3f}",f"{e['p95_ratio']:.3f}",f"{100*e['eta_median']:.3f}%"))
        output+=f'''<h2>Independent seeds and a larger block.</h2><p>{n}×{n} real matrix block, {len(confirmation['specification']['seeds'])} independent compile seeds, clean and robust training with equal budgets. Each random condition uses {draws} fresh simulated assemblies. The physical construction errors remain the same as in the 32×32 test; edge smoothing remains fixed. Results below use grid 8 and reserved inputs. Completed designs: {len(rows)} / {2*len(confirmation['specification']['seeds'])}.</p>
{table(['Compile seed','Training','Random-error multiplier','Median R','Descriptive p95 R','Signal-mode efficiency'],comparison)}
<pre>./scripts/wsl env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/confirm_construction.py --n 64 --seeds 0 1 2 --draws 16</pre>'''
        if footprint:output+=f"<p class=\"section-note\">Physical geometry: {footprint['pitch_um']:.2f} µm phase-feature pitch, {footprint['plate_width_mm']:.3f} mm active plate width, {footprint['total_gap_mm']:.1f} mm summed free-space gaps. Enlarging channel count changes aperture and path length; this is still a small block.</p>"
    return output+'</section>'


def confirmation_controls_section(confirmation,control,resolution,io):
    if not confirmation:return ''
    output='<section id="confirmation-controls"><h2>Controls and operating budget.</h2>'
    if control:
        designs=[('Clean',next(r for r in confirmation['rows'] if r['seed']==0 and not r['noise_aware'])),
                 ('Process only',control['rows'][0]),
                 ('Robust',next(r for r in confirmation['rows'] if r['seed']==0 and r['noise_aware']))]
        comparison=[]
        for label,r in designs:
            select=lambda m:next(e for e in r['evaluations'] if e['oversample']==8 and e['multiplier']==m)
            a,b,c=select(0),select(.5),select(1)
            comparison.append((label,f"{a['median_ratio']:.3f}",f"{b['median_ratio']:.3f} / {b['p95_ratio']:.3f}",f"{c['median_ratio']:.3f} / {c['p95_ratio']:.3f}"))
        output+='<h3>Known-process compensation is a separate control.</h3><p>Matched compile seed 0, identical geometry and optimization budgets. “Process only” trains with deterministic expected edge rounding and no random construction errors; “Robust” adds the random errors. This diagnostic control has one compile seed.</p>'
        output+=table(['Training policy','Nominal R','Half errors: median / p95 R','Full errors: median / p95 R'],comparison)
    if resolution:
        rows=resolution['rows']
        output+='<h3>Resolution and computational-window checks.</h3><p>The same robust seed-0 plates are evaluated without retraining, using matched device draws and reserved inputs. Increasing samples per feature checks spatial resolution; increasing padding checks sensitivity to the finite propagation window and its numerical band limit.</p>'
        output+=table(['Samples / feature','Padding','Random-error multiplier','Median R','Descriptive p95 R'],
                      [(r['oversample'],r['pad_factor'],r['multiplier'],f"{r['median_ratio']:.3f}",f"{r['p95_ratio']:.3f}") for r in rows])
        half=[r for r in rows if r['multiplier']==.5]
        if any(r['p95_ratio']>1 for r in half):
            output+='<div class="note"><strong>The numerical check changes the acceptance result.</strong> The half-error case fails on at least one tested grid or computational window. Its physical accuracy is unresolved; the I/O budget below remains conditional on the original padding-2 model.</div>'
        else:
            output+='<p>The half-error case remains below INT4 at every tested grid/window. This is a useful numerical control, not proof of complete convergence or of the thin-plate physical approximation.</p>'
    if io:
        rows=io['rows'];summaries=[]
        F,ax=fig()
        for i,(bits,impaired) in enumerate([(8,False),(8,True),(10,False),(10,True)]):
            points=[]
            for photons in [30,100,300,1000,3000,10000,30000,100000]:
                selected=[r for r in rows if r['policy']=='Robust' and r['construction_multiplier']==.5 and r['bits']==bits and r['impaired']==impaired and r['photons']==photons]
                if selected:points.append((photons,max(r['p95_ratio'] for r in selected)))
            if not points:continue
            ax.plot([p[0] for p in points],[p[1] for p in points],'-o',color=COLORS[i],ms=3,
                    label=f'{bits}-bit I/O'+(' + assumed noise' if impaired else ' / shot + ADC'))
            accepted=next((p for j,p in enumerate(points) if all(q[1]<=1 for q in points[j:])),None)
            summaries.append((bits,'Included' if impaired else 'Ideal field / no read noise',
                              str(accepted[0]) if accepted else 'None through 100,000',
                              f'{accepted[1]:.3f}' if accepted else 'FAIL'))
        ax.axhline(1,color='#233332',ls='--');ax.set_xscale('log');ax.set_xlabel('Mean detected signal photons / output (calibration)')
        ax.set_ylabel('Worst compile-seed descriptive p95 / INT4');ax.set_title('Construction, input and detector budgets combine');ax.legend(fontsize=7)
        save(F,'construction-io')
        output+='<h3>Input and detector errors consume the remaining margin.</h3><p>Frozen fine-grid transfers are combined with bipolar input quantization, train-calibrated ADC range and strong-LO homodyne shot noise. The additional-noise hypothesis adds 1% input-amplitude σ, 0.02 rad input-phase σ, 0.02 rad reference jitter and 0.25 sqrt-photon electronic read-noise σ. These are scenario assumptions, not measured components.</p>'
        output+='<div class="plots">'+image('construction-io','Robust 64×64 designs at half construction errors. Each curve takes the largest device-p95 across the three compile seeds; calibration uses training data only.')+'</div>'
        output+=table(['Input / ADC bits','Additional noise','First sampled photon count passing, with all higher samples passing','Worst-seed p95 R'],summaries)
        output+='<p class="section-note">This operating-point exploration reuses confirmation inputs and is not another independent model gate. Signal energy fields in the downloadable data are calibration-mean lower bounds for this 64-output block; LO, encoder/routing loss, wall efficiency and electronic energy are excluded. Photon exposure does not establish encoder, switch or readout settling time. Full-matrix and language-model confirmation remain separate gates.</p>'
    output+='<pre>./scripts/wsl python scripts/control_process_compensation.py --seeds 0\n./scripts/wsl python scripts/check_construction_resolution.py\n./scripts/wsl env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/study_construction_io.py</pre></section>'
    return output


def main():
    f,g,s,layer,audit=(load(n) for n in ('frozen.json','geometry.json','scheduling.json','hybrid_layer.json','audit.json'))
    if len(layer['results'])!=5:raise ValueError('hybrid model evaluation incomplete')
    plan=json.loads((ROOT/'configs/levers_measurement_plan.json').read_text())
    plots(f,g,s,layer)
    buildability=load('buildability_pilot.json') if (OUT/'buildability_pilot.json').exists() else None
    buildability_html=buildability_section(buildability)
    tolerances=load('construction_tolerances.json') if (OUT/'construction_tolerances.json').exists() else None
    confirmation=load('construction_confirm_64.json') if (OUT/'construction_confirm_64.json').exists() else None
    construction_html=construction_section(tolerances,confirmation)
    extra_names=('construction_process_control_64.json','construction_resolution.json','construction_io.json')
    control,resolution,io=(load(n) if (OUT/n).exists() else None for n in extra_names)
    controls_html=confirmation_controls_section(confirmation,control,resolution,io)
    candidate_html=candidate_section(ROOT,OUT,PLOTS,image,table)
    projection_html=projection_section(ROOT,OUT,PLOTS,image,table)
    decoder_html=decoder_section(ROOT,OUT,PLOTS,image,table)
    module_html=shared_module_section(ROOT,OUT,PLOTS,image,table)
    source_html=source_routing_section(ROOT,OUT,PLOTS,image,table)
    packed_html=packed_layer_section(ROOT,OUT,PLOTS,image,table)
    stack_html=stack_section(ROOT,OUT,PLOTS,image,table)
    budget_html=budget_section(ROOT,OUT,PLOTS,image,table)
    candidate_names=('candidate_c1_audit.json','candidate_c1_model.json','candidate_c1_validation.json','candidate_c1_package.json','candidate_c1_package_validation.json')
    projection_names=('projection_oracle.json','projection_mono.json','projection_source_control.json','projection_tile_benchmark.json','projection_mono_benchmark.json','projection_tiled_compiled.json','projection_mono_compiled.json','projection_full_audit.json','projection_validation.json','projection_stripe_preview.json','projection_window_mono.json','projection_window_tiled.json','projection_analog.json','projection_envelope_mono.json','projection_envelope_tiled.json','projection_model_variant.json','projection_model_variant_adc10.json')
    decoder_names=('layer_inventory.json','layer_frontend_controls.json','layer_compiler_pilot.json','layer_pilot_diagnosis.json','layer_compile_benchmark.json','layer_receiver_controls.json','layer_attention_preview.json','layer_packing_pilot.json','layer_compiled.json','layer_audit_os4.json','layer_audit_os8.json','layer_receiver_variant.json','layer_operating_envelope.json','layer_validation.json')
    decoder_names += tuple(p.name for p in sorted(OUT.glob('layer_joint_*.json')))
    decoder_names += ('layer_down_stripe_preview.json',)
    decoder_names += ('layer_package.json','layer_package_validation.json')
    decoder_names += ('module_m1_summary.json','module_m1_validation.json')
    decoder_names += ('source_routing_r1_summary.json','source_routing_r1_validation.json','source_routing_r1_joint_summary.json','source_routing_r1_resolution.json')
    decoder_names += tuple('packed_p2/'+name for name in ['matrix_os4.json','matrix_os8.json','matrix_os4_factory8.json','model_os8.json','validation_os4.json','validation_os8.json','finer_controls.json','device_parity.json','summary.json'])
    decoder_names += ('machine_budget_b1.json',)
    for name in ['protocol.json','preflight.json','inputs.json','compiled.json','factory_os8.json','matrix_os8.json','matrix_os4.json','model_os8.json','validation.json','finer_controls.json','summary.json']:
        path=OUT/'stack_s3'/name
        if path.exists():
            item=json.loads(path.read_text())
            if name in ['compiled.json','matrix_os8.json','matrix_os4.json','model_os8.json'] and not item.get('complete',False):continue
            decoder_names += ('stack_s3/'+name,)
    lookup=lambda mode,b:next(r for r in f['encoder'] if r['mode']==mode and r['bits']==b)
    adc4=next(r for r in f['adc'] if r['range_mode']=='global' and r['bits']==8 and r['clip_rms']==4)
    hybrid=next(r for r in layer['results'] if r['bits']==6 and r['bypass_fraction']==.005)
    small_pass=next(r for r in f['hybrid_outliers'] if r['input_bits']==6 and r['bypassed_channels']==3)
    total_macs=sum(p['digital_macs'] for p in hybrid['projections'].values())
    total_weights=sum(p['input_channels']*int(p['digital_macs']/p['bypassed_channels']) for p in hybrid['projections'].values())
    digital_fraction=total_macs/total_weights
    findings=[
        ('Input precision is a real constraint',f"On the 576×576 projection, 4-bit signed input gives {lookup('signed_field',4)['int4_ratio']:.2f}× INT4 error; 8-bit gives {lookup('signed_field',8)['int4_ratio']:.2f}×. Sixteen brightness states do not establish useful signed-field fidelity."),
        ('ADC headroom changes the conclusion',f"With the same 8-bit ADC, changing its calibrated half-range from 4× to 8× RMS changes error from {adc4['int4_ratio']:.2f}× to {f['adc8_selected_on_calibration']['int4_ratio']:.2f}× INT4. The 8× setting was selected using calibration data only."),
        ('A small digital bypass is a viable hypothesis',f"Six-bit input plus calibration-selected outliers ({digital_fraction*100:.2f}% of matrix MACs across the seven projections) gives ΔPPL {hybrid['delta_ppl']:.4f}, below the INT4 layer limit {layer['int4_delta_ppl']:.4f}. Fabrication, routing and detector errors are not included in this layer test."),
        ('Readout replication matters as much as emitters','In the conditional 4096-wide schedule, eight input banks with one readout still take 5.248 ms. With eight readouts they take 0.770 ms, assuming 1 µs operations. These are arithmetic scenarios, not measured speeds.'),
        ('Larger features trade against propagation length','On the frozen 16×16 device, increasing transverse dimensions while keeping gaps fixed fails. Scaling gaps by s² retains the INT4 match through 16× enlargement, including finer-grid checks. That small result is not proof of a manufacturable large matrix.'),
        ('Assembly remains unresolved','Historical combined fabrication/noise simulation is 8.54× INT4 error. Fixing an ADC setting does not resolve plate alignment, gap control or fabrication. No hardware results have been collected.')]
    cards=''.join('<article class="finding"><span class="eyebrow">'+str(i+1).zfill(2)+'</span><h3>'+esc(t)+'</h3><p>'+esc(d)+'</p></article>' for i,(t,d) in enumerate(findings))
    levers=[
        ('Encoder + normalization','SLM/EOM or seeded VCSEL; field LUT, sign rails, fixed carrier or optical rescaling','Complex field, mode overlap, available levels, latency, driver watts'),
        ('Tile geometry','Input/output width, pitch, aperture, plate count and gaps','Held-out error, detected-mode efficiency, path length and tolerances'),
        ('Sharing topology','Dedicated, local sharing, global routing; encoder/readout counts','Route loss, leakage, phase repeatability, valid-result latency and sustained interval'),
        ('Broadcast','One input feeds several fixed matrices','Worst-branch error, photons/branch, detector count and total watts'),
        ('Readout + exposure','Integration, signal/LO power, analog gain, ADC range/bits','Noise, clipping, vector latency, saturation and accepted-result energy'),
        ('Stability + calibration','Mechanical/thermal control and calibration policy','Error versus time/temperature/misalignment and calibration duty cycle'),
        ('Electronic work + hybrid split','Attention, HC/compression, buffering, sparse digital columns','Real per-stage time, bytes, MACs, model quality and token latency')]
    lever_table=table(['Lever','Options','Measurement'],levers)
    layer_table=table(['Input / bypass','ΔPPL','INT4 layer test'],[(('Ideal' if r['bits']==0 else str(r['bits'])+' bits')+' / '+str(100*r['bypass_fraction'])+'%',f"{r['delta_ppl']:.5f}",'PASS' if r['passes_layer_int4'] else 'FAIL') for r in layer['results']])
    geometry_table=table(['Pitch','576-pixel width','Five gaps at d_rel=1'],[(str(p)+' µm',f'{576*p/1000:.2f} mm',f'{5*576*(p*1e-6)**2/(940e-9):.3f} m') for p in (3.76,7.52,25,50,100)])
    ablation_table=table(['Historical isolated impairment','ΔPPL','Layer limit'],[(r['name'].replace('ablate_',''),f"{r['delta_ppl']:.5f}",f"{r['threshold']:.5f}") for r in audit['ablation'] if r['name'] in ('ablate_alignment','ablate_plate_fab','ablate_adc8','ablate_adc8_clip16','ablate_shot_read')])
    sources=''.join('<li><a href="'+esc(x['url'])+'" target="_blank" rel="noopener">'+esc(x['title'])+'</a></li>' for x in plan['sources'] if 'url' in x)
    raw_names=['frozen.json','geometry.json','scheduling.json','audit.json','hybrid_layer.json','capture_template.csv','measurement_plan.json','validation.json']
    if buildability:raw_names.append('buildability_pilot.json')
    for name in ('construction_tolerances.json','construction_confirm_64.json',*extra_names,'construction_validation.json',*candidate_names,*projection_names,*decoder_names):
        if (OUT/name).exists():raw_names.append(name)
    downloads=''
    for n in raw_names:
        p=OUT/n
        if n=='measurement_plan.json':payload=json.dumps(plan,indent=2).encode()
        elif p.exists():payload=p.read_bytes()
        else:continue
        kind='text/csv' if n.endswith('.csv') else 'application/json'
        downloads+='<a href="data:'+kind+';base64,'+base64.b64encode(payload).decode()+'" download="'+n+'">'+esc(n)+'</a>'
    embedded=json.dumps(dict(schedule=s['resource_grid'],eta=f['eta_mode']),separators=(',',':')).replace('<','\\u003c')
    css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f2f3ed;color:#18312e;font:15px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}a{color:#00766c}button,select,input{font:inherit}header,main,footer{max-width:1190px;margin:auto;padding:24px}.brand{font:12px ui-monospace,monospace;letter-spacing:.15em;color:#506c64}h1{font-size:clamp(30px,5vw,48px);font-weight:500;line-height:1.13;letter-spacing:-.045em;margin:20px 0}h2{font-size:27px;font-weight:500;letter-spacing:-.025em;margin:35px 0 14px}h3{font-size:18px;font-weight:550;line-height:1.3}p{max-width:900px}.intro{font-size:17px;color:#486359;max-width:850px}.nav{display:flex;gap:10px;flex-wrap:wrap;margin-top:20px}.nav a,.downloads a{display:inline-block;padding:8px 12px;border:1px solid #b8ccc1;border-radius:6px;text-decoration:none;background:#fff}.badge,.tag{display:inline-block;font:10px ui-monospace,monospace;text-transform:uppercase;letter-spacing:.06em;border:1px solid #b8ccc1;padding:4px 7px;border-radius:4px;margin:3px 5px 3px 0;color:#486359}.badge.strong{background:#164e45;color:#fff;border-color:#164e45}.note{border-left:3px solid #b65e0c;padding:12px 18px;background:#fff8e9;margin:22px 0;font-size:13px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.finding{background:#fff;border:1px solid #c9d4c9;border-radius:10px;padding:22px}.finding p{font-size:13px;color:#486359}.eyebrow{font:11px ui-monospace,monospace;letter-spacing:.1em;color:#507268}.plots{display:grid;grid-template-columns:1fr 1fr;gap:18px}figure{margin:0;background:#fff;border:1px solid #c9d4c9;border-radius:8px;padding:8px;overflow:hidden}figure img{display:block;width:100%;height:auto}figcaption{padding:8px;font-size:11px;color:#536c63}section{scroll-margin-top:20px}.table-wrap{overflow:auto;border:1px solid #c9d4c9;border-radius:8px;background:#fff;margin:16px 0}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:11px 14px;border-bottom:1px solid #dce3da;vertical-align:top}th{background:#e6eee5;font-size:11px;text-transform:uppercase;letter-spacing:.04em}tr:last-child td{border-bottom:0}.calculator{background:#173d35;color:#f0f2e9;border-radius:10px;padding:24px;margin:24px 0}.calculator p{font-size:12px;color:#c4d9ce}.calc-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:15px}.calculator label{font-size:12px;display:block}.calculator select,.calculator input{display:block;width:100%;margin-top:7px;background:#f5f7f1;color:#18312e;border:0;border-radius:5px;padding:10px;min-height:42px}.results{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;border-top:1px solid #4c6c60;padding-top:18px;margin-top:22px}.results span{font-size:11px;display:block;color:#c4d9ce}.results strong{display:block;font:25px ui-monospace,monospace;margin-top:7px}details.protocol{background:#fff;border:1px solid #c9d4c9;border-radius:8px;margin:11px 0;padding:16px 20px}summary{cursor:pointer;font-weight:500}summary b{font:12px ui-monospace,monospace;color:#00766c;margin-right:10px}details p,details li{font-size:13px}code,pre{font-family:ui-monospace,monospace}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#e6eee5;padding:16px;border-radius:6px;font-size:12px}.downloads{display:flex;gap:8px;flex-wrap:wrap}.downloads a{font-size:11px}.muted{color:#526e63;font-size:12px}footer{border-top:1px solid #c9d4c9;color:#526e63;font-size:12px}.section-note{font-size:13px;color:#486359}.source-list{font-size:12px}button:focus-visible,select:focus-visible,a:focus-visible,input:focus-visible{outline:3px solid #b65e0c;outline-offset:3px}@media(max-width:850px){.cards{grid-template-columns:1fr 1fr}.calc-grid{grid-template-columns:1fr 1fr}}@media(max-width:600px){header,main,footer{padding:18px 14px}.cards,.plots{grid-template-columns:1fr}.finding{padding:19px}.results{grid-template-columns:1fr 1fr}.calculator{padding:18px}.calc-grid{gap:12px}h2{font-size:24px}.intro{font-size:15px}th,td{padding:9px 11px;font-size:12px}.nav a{font-size:12px}details.protocol{padding:14px}.tag{font-size:8px}.results strong{font-size:23px}}'''
    widget='''<div class="calculator"><div class="eyebrow" style="color:#c4d9ce">Conditional sizing · major linear maps only</div><h3>Explore input sharing and readout capacity</h3><p>These controls change a mathematical schedule. Every timing is a scenario assumption. All-to-all phase-preserving routing and a suitable large optical tile remain unbuilt.</p><div class="calc-grid">
<label>Physical input / output tile width<select id="width"><option>256</option><option>576</option><option>1024</option><option>2048</option><option selected>4096</option></select></label>
<label>Encoder banks<select id="banks"><option>1</option><option>2</option><option>4</option><option selected>8</option><option>16</option><option>32</option></select></label>
<label>Readout banks<select id="readers"><option value="one">One total</option><option value="same" selected>Same as encoder banks</option><option value="four">4 × encoder banks</option></select></label>
<label>Requested broadcast<select id="fan"><option>1</option><option>4</option></select></label>
<label>Input sign arrangement<select id="rails"><option value="1">One field channel / input</option><option value="2">Two rails / logical input</option></select></label>
<label>Serial operation duration<select id="cycle"><option value="1" selected>1 µs · assumed</option><option value="10">10 µs · assumed</option><option value="100">100 µs · assumed</option></select></label>
<label>Added electronic time / token<select id="digital"><option value="0">0 ms · excluded</option><option value="1">1 ms · assumed</option><option value="5" selected>5 ms · assumed</option><option value="10">10 ms · assumed</option><option value="50">50 ms · assumed</option></select></label>
<label>Route signal loss<select id="loss"><option value="0">0 dB · ideal</option><option value="3" selected>3 dB · assumed</option><option value="6">6 dB · assumed</option><option value="12">12 dB · assumed</option></select></label></div>
<div class="results" aria-live="polite"><div><span>12-emitter dies</span><strong id="array-count"></strong></div><div><span>Logical readout modes</span><strong id="det-count"></strong></div><div><span>Optical time / token</span><strong id="opt-time"></strong></div><div><span>Conditional rate incl. electronics</span><strong id="token-rate"></strong></div></div><p id="calc-detail"></p><p id="calc-power"></p><p>A readout mode is not a single physical photodiode: balanced homodyne hardware and camera reconstruction have different parts counts. Dual rails reduce logical input capacity at a fixed emitter count. None of these controls establishes useful 4096-channel optical fidelity.</p></div>'''
    body=f'''<header><div class="brand">LIGHT / DESIGN-SPACE STUDY</div><h1>What controls the machine.</h1><p class="intro">Measured quantities we need, software experiments we can reproduce, and hardware tests that turn assumptions into specifications.</p><span class="badge strong">0 hardware measurements</span><span class="badge">Frozen real matrix: 576 × 576</span><span class="badge">Wave geometry: 16 × 16</span><span class="badge">Model check: one decoder layer</span><nav class="nav"><a href="#findings">Findings</a><a href="#accuracy">Accuracy</a><a href="#sharing">Sharing</a><a href="#geometry">Geometry</a><a href="#tests">Test protocols</a><a href="#evidence">Evidence</a><a href="/">3D block ↗</a></nav></header><main>
<section id="findings"><div class="note"><strong>Read the evidence labels.</strong> New results below are simulations and conditional accounting. The earlier bank-count table assumed unmeasured cycle times and sufficient routing/readout. A parts count is not yet a bill of materials.</div><div class="cards">{cards}</div><h2>Levers and observables</h2>{lever_table}</section>
<section id="accuracy"><h2>Accuracy sets the usable operating region.</h2><p>R = held-out activation error / error of the same matrix quantized to INT4-RTN, g128. R ≤ 1 matches that matrix baseline. The historical G2 median threshold R ≤ 1.5 is a separate screening criterion. All gains and selected bypass columns are fitted on training calibration data, then frozen on validation.</p><div class="plots">{image('input-precision','Frozen 576×576 projection. Magnitude + sign states are not the same bit budget as a bipolar DAC.')}{image('adc-range','Calibration and validation are disjoint. Range is a half-range measured in clean calibration RMS.')}{image('outlier-bypass','Only the selected columns are handled digitally; their weights, reads and MACs must be paid.')}{image('joint-noise','Eight-bit ADC; 1% input amplitude error; 0.02 rad input phase error and reference jitter; 12 static/noise draws. Dotted curves show descriptive p95.')}{image('normalization','Eight-bit input and ADC, reference jitter 0.02 rad. Equal calibration photon counts do not imply identical physical normalization or vector-by-vector SNR.')}{image('route-phase','Ideal compensation of a KNOWN fixed phase; does not prove a real steering system maintains mode shape or can estimate phase fast enough.')}</div>
<div class="note">The sixteen-level input animation is a conceptual rendering. The real-activation experiment does not support sixteen brightness levels as a sufficiently accurate signed optical input.</div>
<h2>The hybrid check reaches the model.</h2><p>All seven existing compiled projections of SmolLM2 layer 15 were substituted. Evaluation: {layer['predicted_tokens']:,} predicted WikiText-2 test tokens, {layer['windows']} nonoverlapping 1024-token windows. Baseline perplexity {layer['baseline_ppl']:.6f}; allowable INT4 layer increase {layer['int4_delta_ppl']:.6f}. This is one layer with ideal fabrication/readout, not the whole optical network.</p>{layer_table}<div class="plots">{image('hybrid-layer','The four-bit / 5% bypass case still fails the layer benchmark even though it passes the q_proj matrix test.')}</div>
<p class="section-note">Why the software option can help: remove calibration-selected high-energy channels before the optical DAC sets its per-vector range. Compute their exact matrix columns electronically and add that result once. The remaining optical input has a less extreme dynamic range. Current tests use ideal sign encoding and a calibrated per-vector scaling convention; physical realization and its bandwidth/power remain H1 measurements.</p></section>
<section id="sharing"><h2>Sharing is a resource and photon trade.</h2>{widget}<div class="plots">{image('sharing','4096-wide conditional schedule; no broadcast, 1 µs latency and intervals, electronics excluded.')}{image('pipeline','Same 4096-wide graph; arbitrary timing inputs demonstrate latency versus initiation interval, not component performance.')}</div>
<p>The count covers the major linear maps in the existing V4-Pro budget. Its graph has 367 conservative optical barriers and 5,248 tile evaluations at width 4096. Query normalization, attention, compression, index/router scoring, Hyper-Connections, nonlinearities, accumulation and data transfer require an electronic budget. Expert branches may be interleaved more aggressively than this barrier model. Shared-input broadcast still consumes independent readout and source energy.</p>
<p>Graph algebra is another option: the official model has adjacent grouped output factors with no intervening nonlinearity. Fusing their ideal matrices removes a conversion boundary but increases dense weights and tile evaluations. In this accounting it slows the eight-bank schedule at widths 576 and 4096. No fused optical compiler was tested.</p></section>
<section id="geometry"><h2>Bigger laterally changes the optical path.</h2><div class="plots">{image('geometry','Frozen 16×16 device, 3 plates. No retraining. Finer-grid checks are included for s = 1, 4 and 16.')}</div><p>At fixed wavelength, paraxial similarity scales transverse dimensions by s and free-space gaps by s². Etch depths stay unchanged. The scalar angular-spectrum model is not exactly paraxial, so its response changes somewhat even with quadratic gaps; measured error is what decides acceptance.</p>{geometry_table}<p class="section-note">The table is dimensional accounting for the repo's P=576, K=4, d_rel=1 geometry, not a universal minimum machine length. New compilation, lenses/relays or folded paths can change the design and need their own accuracy and tolerance tests. A small frozen-device success does not establish 4096-channel construction.</p>
<h2>Existing assembly failures remain part of the evidence.</h2>{ablation_table}<p>These historical one-layer ablations isolate causes under the repository's modeled errors. The combined G2 case still fails. The small geometry study has different robustness from the full 576-channel matrix; do not transfer its numerical tolerances to a large plate stack.</p></section>
<section id="tests"><h2>Tests that produce specifications.</h2><p>Begin with numerical error allocation, then characterize one channel and its readout, then a bank switching between two paths. Each test records accuracy, complete latency, sustained initiation interval, signal/reference power, wall energy and calibration policy.</p>{protocol_cards(plan)}<h3>A capture format and scorer are ready.</h3><p>Calibration rows must be steady-state and use different vector IDs from validation. The scorer freezes one gain per route, rejects incomplete or changing validation sets, and reports the earliest tested times that pass without later sampled failures. It does not infer continuous settling or a p99 guarantee.</p><pre>split,route,condition,repeat,elapsed_ns,vector_id,output_channel,target,int4,measured\n\n./scripts/wsl python scripts/score_optical_measurements.py capture.csv --output capture_score.json</pre><p class="section-note">No example observations are presented as real captures. The downloadable capture template contains only a header. Planned hardware experiments remain marked not run.</p></section>
<section id="evidence"><h2>Reproduce and inspect.</h2><p>Each data file carries source hashes and evidence labels. Twelve noise draws and four small-geometry device draws are descriptive simulations, not production yield or hardware tail statistics. The full one-layer result uses the separate WikiText-2 test set; matrix exploration uses WikiText-2 validation.</p><pre>./scripts/wsl env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/study_system_levers.py --draws 12\n./scripts/wsl env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/study_hybrid_layer.py\n./scripts/wsl python scripts/report_system_levers.py\n./scripts/wsl python -m pytest -q tests/test_sharing.py tests/test_levers.py tests/test_measurement.py tests/test_hybrid_input.py</pre><div class="downloads">{downloads}</div><h3>Primary references</h3><ul class="source-list">{sources}</ul></section></main><footer>Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · Local-only report · No hardware qualification or purchasing claim</footer>'''
    js='''const study=JSON.parse(document.getElementById('study-data').textContent);const el=id=>document.getElementById(id);function update(){const width=+el('width').value,banks=+el('banks').value,readers=el('readers').value==='one'?1:banks*(el('readers').value==='four'?4:1),fan=+el('fan').value,rails=+el('rails').value,cycle=+el('cycle').value,digital=+el('digital').value,loss=+el('loss').value;const row=study.schedule.find(r=>r.resources.input_width===width&&r.resources.encoder_banks===banks&&r.resources.readout_banks===readers&&r.resources.broadcast===fan&&r.resources.rails===rails);if(!row)throw new Error('Missing precomputed schedule');const optical=row.optical_us*cycle/1000;el('array-count').textContent=row.arrays12.toLocaleString();el('det-count').textContent=row.detector_channels.toLocaleString();el('opt-time').textContent=optical.toFixed(3)+' ms';el('token-rate').textContent=(1000/(optical+digital)).toFixed(1)+'/s';el('calc-detail').textContent='Logical inputs per tile: '+Math.floor(width/rails).toLocaleString()+'. Encoder launches: '+row.encoder_launches.toLocaleString()+'. Detector tile evaluations: '+row.tile_evaluations.toLocaleString()+'. Requested broadcast is limited by available readout banks.';const branches=Math.min(fan,readers),energy=branches*width*1000*6.62607015e-34*299792458/(940e-9)/study.eta*10**(loss/10),power=energy/(cycle*1e-6);el('calc-power').textContent='Signal-only source floor for a full '+branches+'-branch launch: '+(power*1000).toFixed(2)+' mW, assuming 1000 detected photons/output and the 576-channel efficiency transfers to this tile. Assumes exposure equals the chosen cycle. LO, encoder loss, wall-plug loss and electronics are excluded.';}['width','banks','readers','fan','rails','cycle','digital','loss'].forEach(id=>el(id).addEventListener('change',update));update();'''
    js+="document.querySelectorAll('a[href^=\"#\"]').forEach(a=>a.addEventListener('click',e=>{const target=document.getElementById(a.getAttribute('href').slice(1));if(target){e.preventDefault();target.scrollIntoView({behavior:'smooth'});}}));"
    body=body.replace('<h2>Levers and observables</h2>','<p class="section-note">Component compatibility is another gate: the commercial 12-channel VCSEL example is an 850 nm multimode die, while these optical runs use 940 nm. Its packaging, wavelength and spatial-mode behavior must be qualified before it becomes a source candidate; the array count alone does not establish compatibility.</p><h2>Levers and observables</h2>')
    body=body.replace('<a href="/">3D block ↗</a>','<a href="/#block" target="_top">3D block ↗</a>')
    body=body.replace('<section id="geometry">',buildability_html+construction_html+controls_html+'<section id="geometry">')
    if buildability:body=body.replace('<a href="#tests">Test protocols</a>','<a href="#software-tests">New software tests</a><a href="#tests">Test protocols</a>')
    if tolerances:body=body.replace('<a href="#tests">Test protocols</a>','<a href="#tolerances">Tolerances</a><a href="#tests">Test protocols</a>')
    if io:body=body.replace('<a href="#tests">Test protocols</a>','<a href="#confirmation-controls">Operating budget</a><a href="#tests">Test protocols</a>')
    if candidate_html:
        body=body.replace('<section id="findings">',candidate_html+'<section id="findings">')
        body=body.replace('<nav class="nav">','<nav class="nav"><a href="#candidate-c1">Candidate C1</a>')
    if projection_html:
        body=body.replace('<section id="candidate-c1">',projection_html+'<section id="candidate-c1">')
        body=body.replace('<nav class="nav">','<nav class="nav"><a href="#full-projection">Full projection</a>')
    if decoder_html:
        body=body.replace('<section id="full-projection">',decoder_html+'<section id="full-projection">')
        body=body.replace('<nav class="nav">','<nav class="nav"><a href="#decoder-layer">Full decoder layer</a>')
    if module_html:
        body=body.replace('<section id="decoder-layer">',module_html+'<section id="decoder-layer">')
        body=body.replace('<nav class="nav">','<nav class="nav"><a href="#shared-module">Shared-plate module</a>')
    if source_html:
        body=body.replace('<section id="shared-module">',source_html+'<section id="shared-module">')
        body=body.replace('<nav class="nav">','<nav class="nav"><a href="#source-routing">Source + routing</a>')
    if packed_html:
        body=body.replace('<section id="source-routing">',packed_html+'<section id="source-routing">')
        body=body.replace('<nav class="nav">','<nav class="nav"><a href="#packed-layer">Complete shared layer</a>')
    if budget_html:
        body=body.replace('<section id="packed-layer">',budget_html+'<section id="packed-layer">')
        body=body.replace('<nav class="nav">','<nav class="nav"><a href="#machine-budget">Area + timing + electronics</a>')
    if stack_html:
        target='<section id="machine-budget">' if budget_html else '<section id="packed-layer">'
        body=body.replace(target,stack_html+target)
        body=body.replace('<nav class="nav">','<nav class="nav"><a href="#stack-s3">Three-layer test</a>')
    body=body.replace('tests/test_hybrid_input.py</pre>','tests/test_hybrid_input.py tests/test_buildability.py</pre>')
    body=body.replace('tests/test_buildability.py</pre>','tests/test_buildability.py tests/test_tolerances.py</pre>')
    body=body.replace('tests/test_tolerances.py</pre>','tests/test_tolerances.py tests/test_candidate.py</pre>')
    body=body.replace('tests/test_candidate.py</pre>','tests/test_candidate.py tests/test_projection.py tests/test_edge_fast.py tests/test_batch_glass.py</pre>')
    body=body.replace('tests/test_batch_glass.py</pre>','tests/test_batch_glass.py tests/test_analog_accum.py</pre>')
    body=body.replace('tests/test_analog_accum.py</pre>','tests/test_analog_accum.py tests/test_layer_tiles.py</pre>')
    body=body.replace('tests/test_layer_tiles.py</pre>','tests/test_layer_tiles.py tests/test_plate_layout.py tests/test_tile_array.py</pre>')
    body=body.replace('tests/test_tile_array.py</pre>','tests/test_tile_array.py tests/test_shared_module.py tests/test_module_assay.py</pre>')
    body=body.replace('tests/test_module_assay.py</pre>','tests/test_module_assay.py tests/test_source_routing.py</pre>')
    body=body.replace('tests/test_source_routing.py</pre>','tests/test_source_routing.py tests/test_packed_layer.py tests/test_packed_runtime.py</pre>')
    body=body.replace('tests/test_packed_runtime.py</pre>','tests/test_packed_runtime.py tests/test_streamed_module.py</pre>')
    body=body.replace('tests/test_streamed_module.py</pre>','tests/test_streamed_module.py tests/test_separable_fft.py</pre>')
    body=body.replace('tests/test_separable_fft.py</pre>','tests/test_separable_fft.py tests/test_stacked_layer.py tests/test_machine_budget.py</pre>')
    report='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Light — Levers, Evidence and Tests</title><style>'+css+'</style></head><body>'+body+'<script id="study-data" type="application/json">'+embedded+'</script><script>'+js+'</script></body></html>'
    (OUT/'index.html').write_text(report,encoding='utf-8')
    (OUT/'measurement_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    (OUT/'widget.js').write_text(js,encoding='utf-8')
    manifest=dict(generated_utc=datetime.now(timezone.utc).isoformat(),hardware_measurements=0,
                  source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [OUT/n for n in ['frozen.json','geometry.json','scheduling.json','hybrid_layer.json','audit.json']]},
                  report_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  new_layer_hybrid_delta_ppl=hybrid['delta_ppl'],hybrid_digital_mac_fraction=digital_fraction,
                  figure_count=len(list(PLOTS.glob('*.png'))))
    if buildability:manifest['source_sha256']['reports/system_levers/buildability_pilot.json']=hashlib.sha256((OUT/'buildability_pilot.json').read_bytes()).hexdigest()
    if candidate_html:manifest['source_sha256']['scripts/report_candidate_c1.py']=hashlib.sha256((ROOT/'scripts/report_candidate_c1.py').read_bytes()).hexdigest()
    if projection_html:manifest['source_sha256']['scripts/report_projection.py']=hashlib.sha256((ROOT/'scripts/report_projection.py').read_bytes()).hexdigest()
    if decoder_html:manifest['source_sha256']['scripts/report_decoder_layer.py']=hashlib.sha256((ROOT/'scripts/report_decoder_layer.py').read_bytes()).hexdigest()
    if module_html:manifest['source_sha256']['scripts/report_shared_module.py']=hashlib.sha256((ROOT/'scripts/report_shared_module.py').read_bytes()).hexdigest()
    if source_html:manifest['source_sha256']['scripts/report_source_routing.py']=hashlib.sha256((ROOT/'scripts/report_source_routing.py').read_bytes()).hexdigest()
    if packed_html:manifest['source_sha256']['scripts/report_packed_layer.py']=hashlib.sha256((ROOT/'scripts/report_packed_layer.py').read_bytes()).hexdigest()
    if stack_html or budget_html:manifest['source_sha256']['scripts/report_stack_s3.py']=hashlib.sha256((ROOT/'scripts/report_stack_s3.py').read_bytes()).hexdigest()
    for name in ('construction_tolerances.json','construction_confirm_64.json',*extra_names,'construction_validation.json',*candidate_names,*projection_names,*decoder_names):
        if (OUT/name).exists():manifest['source_sha256']['reports/system_levers/'+name]=hashlib.sha256((OUT/name).read_bytes()).hexdigest()
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(dict(report=str(OUT/'index.html'),bytes=len(report.encode()),figures=manifest['figure_count'],hybrid_mac_percent=digital_fraction*100)))


if __name__=='__main__':main()

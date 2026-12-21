"""M1 paired-module construction evidence for the existing phone report."""
import json
import numpy as np
import matplotlib.pyplot as plt


def shared_module_section(root,out,plots,image,table):
    path=out/'module_m1_summary.json'
    if not path.exists():return ''
    data=json.loads(path.read_text());screens=data['sampled_screens']
    result='<section id="shared-module"><h2>Shared plates: construction and crosstalk together.</h2><p>M1 tests 2×2 and 4×4 groups of existing 64-mode q_proj tiles. Each of the four complete plates moves about the module center. Etch errors, shared process offsets, wavelength, all five gaps and inter-region optical paths are present in the same scalar wave calculation.</p>'
    if not data['complete']:
        result+=f'<div class="note"><strong>Screen in progress.</strong> {len(data["nominal"])}/16 fine-grid assembled modules are collected. Higher-resolution, computational-window and post-calibration controls remain part of the campaign. These are preliminary scores.</div>'
    else:
        passed=all(s['all_sampled_pass'] for s in screens)
        result+=f'<div class="note"><strong>Nominal sampled accuracy screen: {"PASS" if passed else "FAIL"}.</strong> Eight paired assemblies per module size, four dynamic readout repetitions per assembly. Both the complete submatrix and the same four-mask core are tested against their matching INT4-RTN g128 reference. This is a sampled construction screen, not a production-yield guarantee or a packed decoder-layer qualification.</div>'
    result+='<p>Active region width is 0.963 mm, with 0.963 mm opaque gaps at each mask plane and no walls between planes. The 4×4 active mosaic spans 6.738 mm; the 2×2 mosaic spans 2.888 mm. Four shared plates hold sixteen optical paths in the larger module. The nominal profile uses ±0.470 µm translation, ±0.25 mrad in-plane rotation, ±1.203 µm per-gap variation, 0.025 rad pixel etch σ and shared etch-level offsets. Reference phase is matched at factory calibration.</p>'
    if screens:
        result+=table(['Tile grouping','Assemblies','Matched-core median R','Descriptive p95 R','Largest sampled core R','Complete-patch median R','Sampled joint gate'],[
             (f'{s["side"]} × {s["side"]}',s['assemblies'],f'{s["core_median"]:.3f}',f'{s["core_p95"]:.3f}',f'{s["core_max"]:.3f}',f'{s["full_median"]:.3f}','PASS' if s['all_sampled_pass'] else 'FAIL') for s in screens])
        result+='<p class="section-note">The matched core is the identical 128×128 weight submatrix and identical validation vectors in both layouts. The complete 4×4 test covers a different 256×256 submatrix; its lower R cannot be used directly to rank the layouts. The masks are reused unchanged from their standalone compilation. Spatially correlated geometry and neighboring paths can improve or worsen a fixed mask’s error.</p>'
        fig,ax=plt.subplots(figsize=(6.4,4.2),layout='constrained')
        assemblies=sorted({r['assembly'] for r in data['nominal']})
        for assembly in assemblies:
            rows=sorted([r for r in data['nominal'] if r['assembly']==assembly],key=lambda r:r['side'])
            if len(rows)==2:ax.plot([0,1],[r['core_R'] for r in rows],'-o',color='#759ab6',alpha=.75,markersize=4)
        ax.axhline(1,color='#233332',ls='--');ax.set_xticks([0,1],['2 × 2 tiles','4 × 4 tiles']);ax.set_xlim(-.25,1.25)
        ax.set_ylabel('Same 128 × 128 core error / INT4 error');ax.set_title('Matched masks, joint propagation and shared sheet pose')
        fig.savefig(plots/'module-m1-paired.png');fig.savefig(plots/'module-m1-paired.svg');plt.close(fig)
        result+='<div class="plots">'+image('module-m1-paired','Each line joins the same assembly draw in two layouts. Scores are medians of four dynamic-noise repetitions. One physical 64-mode encoder error realization is held fixed across this construction study.')+'</div>'
    if data['numerical']:
        result+='<h3>Resolution and window controls.</h3>'
        special=[r for r in data['numerical'] if r['high_grid']==12 or r['high_padding']==4]
        entries=[]
        for side in [2,4]:
            values=[r for r in data['numerical'] if r['side']==side and r['low_grid']==4 and r['high_grid']==8]
            if values:entries.append((f'{side}×{side}, grids 4→8',len(values),f'{max(r["core_clean_change_over_int4_error"] for r in values):.3f}',f'{max(r["core_fixed_cal_R_change"] for r in values):.4f}'))
        for r in special:entries.append((f'4×4, grid {r["low_grid"]}→{r["high_grid"]}, padding {r["low_padding"]}→{r["high_padding"]}',1,f'{r["core_clean_change_over_int4_error"]:.3f}',f'{r["core_fixed_cal_R_change"]:.4f}'))
        result+=table(['Control','Assembly comparisons','Largest clean prediction change / INT4 error','Largest core R change, fixed finer calibration'],entries)
        result+='<p class="section-note">Clean differences use the same encoded inputs, encoder errors and finer-grid scalar gains, before stochastic readout and ADC. Both numerical grids reuse the finer-grid factory calibration for the R-change control. Grid refinement and enlarging the computational window check different numerical issues. No mask is retrained.</p>'
    if data['drift']:
        result+='<h3>Post-calibration internal plate motion.</h3><p>The same fabricated module receives independent half-nominal lateral and rotational increments and longitudinal plate-position changes. Input and detector planes remain fixed, so the gap changes sum to zero. The primary drift score keeps nominal gains, ADC range and photon normalization frozen.</p>'
        result+=table(['Grouping','Core R, frozen calibration','Core R, full factory recalibration control','Total signal-path change'],[
             (f'{r["side"]}×{r["side"]}',f'{r["core_R"]:.3f}',f'{r["recalibrated_core_R"]:.3f}',f'{r["total_path_change_m"]*1e9:.3g} nm') for r in data['drift']])
        result+='<p class="section-note">The recalibrated diagnostic fits only training vectors and resets scalar gain, ADC headroom and useful-photon normalization. It is not gain-only compensation. The drift is a geometric displacement probe on one assembly, not a measured drift rate or calibration interval.</p>'
    if data['reference']:
        result+='<h3>Reference-arm path drift is a separate constraint.</h3><p>Changing only the reference path rotates C by exp(−i 2πΔL/λ), without changing signal-mode power or the diffractive propagation. Nominal calibration stays frozen. The normal readout jitter of 0.02 rad remains present.</p>'
        result+=table(['Grouping','Reference path change','Full-patch R','Matched-core R'],[(f'{r["side"]}×{r["side"]}',f'+{r["path_change_nm"]} nm',f'{r["full_R"]:.3f}',f'{r["core_R"]:.3f}') for r in data['reference']])
        result+='<p class="section-note">These are static positive reference-path offsets on assembly 0. They do not set a universal bidirectional drift tolerance or validate a phase-tracking system. The main construction screen assumes the omitted global optical carrier is matched by the reference at factory calibration.</p>'
    if data['isolation']:
        values=[r['diagonal_complex_change_fraction'] for r in data['isolation']]
        result+=f'<h3>Neighbor-path and gap controls.</h3><p>For six selected source ports, the same entire plate pose and computational window are retained while neighboring apertures are blocked. Opening the neighboring paths changes the active port’s diagonal complex transfer by {100*min(values):.2f}–{100*max(values):.2f}%. These are selected-port controls, not a complete isolated-module replay.</p>'
    if data['clear']:
        r=data['clear'][0];result+=f'<p>Leaving the inter-region gaps transparent instead gives full-patch R = {r["full_R"]:.3f} and matched-core R = {r["core_R"]:.3f} on assembly 0, after its own training-only factory calibration. The opaque gap pattern is therefore part of the tested design. Jointly recompiling the shared plates could change these packing results.</p>'
    result+='<p class="section-note">This tests a q_proj submatrix with serial illumination and its own selected receiver. Parallel broadcast, a fully packed decoder, actual source/routing hardware and timing/power/cost are not qualified. The model retains thin scalar masks, local edge-cell profiles and flat parallel planes; plate bow, out-of-plane tilt, thickness and polarization remain unmodeled. No hardware measurements or purchases are involved.</p></section>'
    return result

"""B1 unpriced area, timing, conversion and digital-attention accounting."""
import json
from pathlib import Path
from owc.machine_budget import geometry,layout,schedule,timing_scenario,digital_attention,width_scenario
from stack_s3_common import ROOT,OUT,hashes,write


def main():
    shapes=json.loads((ROOT/'reports/system_levers/layer_inventory.json').read_text())['shapes'];p2=json.loads((ROOT/'reports/system_levers/packed_p2/summary.json').read_text())
    wavelength=json.loads((ROOT/'reports/system_levers/packed_p2/m00_os8.json').read_text())['wavelength_m']
    carrier=p2['factory']['carrier_photons_per_exposure'];energy=carrier*6.62607015e-34*299792458/wavelength
    lanes=[1,2,4,8,16,32,64];accounts=[schedule(shapes,n,n) for n in lanes];base=accounts[0]
    scales=[.5,1,2,4];per_layer=sum(m*n for m,n in shapes.values());layers=30
    result=dict(id='B1',hardware_measurements=0,assumptions=dict(native_accuracy_point='P2: one matched64-mode lane, feature scale1; S3 tests three layers with this same lane count',
        parallel_schedule='Independent matched input/output lanes; barrier between projections. Every active lane parks zero for32tau before its projection chunk. Accuracy for parallel lanes is unqualified.',
        timing='Hypothetical encoder time constants only. Sequential bare optical flight is added per read step with retimed controls assumed. Routing path, plate thickness and all digital delays are additional.',
        geometry='Paraxial geometric scaling: transverse dimensions scale by s and gaps by s^2. Only scale1 has full-layer optical accuracy evidence.',
        prices='No prices or component-energy estimates are supplied. Counts are coefficients for a future measured/quoted cost model.'),
        geometry=[geometry(scale=s) for s in scales],layouts=[layout(n) for n in [per_layer,3*per_layer,layers*per_layer,1_000_000_000]],
        accounts=accounts,width_scenarios=[width_scenario(shapes,n) for n in [32,64,128,256]],timing=[dict(lanes=a['matched_lanes'],**timing_scenario(a,tau)) for a in accounts for tau in [.1,1,10,100,1000]],
        attention=[digital_attention(context) for context in [128,1024,8192]],
        source_energy=dict(carrier_joule_per_encoder_tau=energy,p2_carrier_control_floor_joule=p2['primary_source_carrier_energy_floor_joule_per_layer'],
            recomputed_nominal_floor_joule=energy*base['source_active_lane_tau'],
            ADC_energy_per_conversion_equal_to_carrier_floor_joule=p2['primary_source_carrier_energy_floor_joule_per_layer']/base['adc_scalar_conversions'],
            DAC_energy_per_scheduled_load_equal_to_carrier_floor_joule=p2['primary_source_carrier_energy_floor_joule_per_layer']/base['dac_scalar_loads_scheduled'],
            sensitivity=[dict(hypothetical_energy_per_conversion_joule=e,ADC_joule_per_layer=e*base['adc_scalar_conversions'],DAC_joule_per_layer=e*base['dac_scalar_loads_scheduled']) for e in [1e-12,1e-11,1e-10,1e-9]],
            excludes='local oscillator, laser wall efficiency, routing/encoder losses before modeled plane, electronic transport, digital work, cooling and idle time'),
        source_sha256=hashes([Path(__file__),ROOT/'owc/machine_budget.py',ROOT/'reports/system_levers/layer_inventory.json',ROOT/'reports/system_levers/packed_p2/summary.json',ROOT/'reports/system_levers/packed_p2/m00_os8.json']))
    if (OUT/'inputs.json').exists():
        meta=json.loads((OUT/'inputs.json').read_text());result['native_architecture']=meta['architecture']
        result['source_sha256'].update(hashes([OUT/'inputs.json']))
        for row in result['attention']:row['within_native_context_limit']=row['context']<=meta['architecture']['max_context']
        arch=meta['architecture'];result['digital_head']=dict(MACs_per_generated_token=arch['hidden']*arch['vocab'],weight_count=arch['hidden']*arch['vocab'],
            illustrative_FP16_storage_bytes=2*arch['hidden']*arch['vocab'],note='LM head remains digital in S3. FP16 storage is an accounting scenario; model accuracy tests use float32.')
    if (OUT/'factory_os8.json').exists():
        factory=json.loads((OUT/'factory_os8.json').read_text())['factories'];result['S3_carrier_floor_joule']=factory['primary']['carrier_photons_per_exposure']*6.62607015e-34*299792458/wavelength*6272*3
        result['source_sha256'].update(hashes([OUT/'factory_os8.json']))
    write(ROOT/'reports/system_levers/machine_budget_b1.json',result)
    print('B1 COMPLETE',json.dumps(dict(plates_per_billion=result['layouts'][-1]['plates'],ADC_break_even_pJ=result['source_energy']['ADC_energy_per_conversion_equal_to_carrier_floor_joule']*1e12)),flush=True)


if __name__=='__main__':main()

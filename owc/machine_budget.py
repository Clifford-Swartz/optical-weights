"""Engineering accounting with explicit schedules and unpriced components.

Only the P=1, scale=1 operating point has P2 accuracy evidence. Parallel lanes
and geometrically enlarged layouts below are conditional resource scenarios.
No component bandwidth, energy/conversion, pricing or whole-machine speed is
inferred from a simulation time constant.
"""
import math


def geometry(wavelength=940e-9,pitch_wl=16,tile_side=64,module_side=4,gap_pixels=64,plates=4,scale=1.):
    if scale<=0:raise ValueError('positive geometric scale required')
    pitch=wavelength*pitch_wl*scale
    width=(tile_side*module_side+gap_pixels*(module_side-1))*pitch
    gap=tile_side*pitch*pitch/wavelength
    return dict(scale=scale,feature_pitch_m=pitch,module_width_m=width,plate_area_m2=width*width,
                bare_gap_path_m=(plates+1)*gap,bare_module_box_m3=width*width*(plates+1)*gap,
                phase_path_equivalent_m=.025*wavelength/(2*math.pi))


def layout(weights,scale=1.):
    if weights<1:raise ValueError('positive fixed-weight count required')
    modules=math.ceil(weights/65536);g=geometry(scale=scale)
    return dict(weights=weights,modules=modules,plates=4*modules,capacity_weights=modules*65536,
                gross_plate_area_m2=4*modules*g['plate_area_m2'],sum_module_footprints_m2=modules*g['plate_area_m2'],
                sum_bare_module_boxes_m3=modules*g['bare_module_box_m3'],geometry=g)


def schedule(shapes,input_banks=1,receiver_banks=1):
    if min(input_banks,receiver_banks)<1:raise ValueError('positive bank counts required')
    lanes=min(input_banks,receiver_banks);tiles={n:(m//64)*(k//64) for n,(m,k) in shapes.items()}
    if any(m%64 or k%64 for m,k in shapes.values()):raise ValueError('complete64-mode regions required')
    steps=sum(math.ceil(v/lanes) for v in tiles.values());active=sum(min(lanes,v) for v in tiles.values())
    reads=sum(tiles.values());guards=len(tiles)
    # Feasible schedule: a barrier between projections; contiguous tile chunks
    # run on independent matched lanes, each starting with the registered guard.
    ticks=7*steps+32*guards
    stages=[('q_proj','k_proj','v_proj'),('o_proj',),('gate_proj','up_proj'),('down_proj',)]
    optimistic=sum(7*math.ceil(sum(tiles[n] for n in group)/lanes)+32 for group in stages)
    return dict(input_banks=input_banks,receiver_banks=receiver_banks,matched_lanes=lanes,reads=reads,
                feasible_control_tau=ticks,optimistic_control_lower_bound_tau=optimistic,read_steps=steps,
                source_active_lane_tau=7*reads+32*active,source_always_on_lane_tau=lanes*ticks,
                input_channels=64*input_banks,receiver_modes=64*receiver_banks,
                adc_scalar_conversions=64*reads,dac_scalar_loads_scheduled=64*(reads+guards),
                final_projection_scalars=sum(m for m,k in shapes.values()),
                digital_gain_multiplies=64*reads,digital_partial_sum_adds=sum(m*(k//64-1) for m,k in shapes.values()),
                adc_raw_bits=10*64*reads,dac_raw_bits=8*64*(reads+guards))


def timing_scenario(account,tau_ns,scale=1.,extra_path_delay_ns=0.):
    if tau_ns<=0 or extra_path_delay_ns<0:raise ValueError('invalid time scenario')
    flight=geometry(scale=scale)['bare_gap_path_m']/299792458*1e9+extra_path_delay_ns
    value=account['feasible_control_tau']*tau_ns+account['read_steps']*flight
    return dict(encoder_tau_ns=tau_ns,transverse_scale=scale,bare_flight_ns=flight,
                conditional_static_layer_ns=value,
                aggregate_ADC_samples_per_second=account['adc_scalar_conversions']/(value*1e-9),
                raw_ADC_bits_per_second=account['adc_raw_bits']/(value*1e-9))


def digital_attention(context,layers=30,hidden=576,kv_width=192,bits=16):
    if min(context,layers,hidden,kv_width,bits)<1:raise ValueError('positive attention dimensions required')
    return dict(context=context,cache_precision_bits=bits,
                kv_cache_bytes=context*layers*2*kv_width*bits/8,
                ideal_KV_read_bytes_per_generated_token=context*layers*2*kv_width*bits/8,
                KV_write_bytes_per_generated_token=layers*2*kv_width*bits/8,
                QK_and_AV_MACs_per_generated_token=2*hidden*context*layers,
                excludes='norms, softmax, rotary embeddings, sampling, memory overhead and all remaining electronics')


def width_scenario(shapes,width):
    if width<1:raise ValueError('positive bank width required')
    tiles={name:math.ceil(m/width)*math.ceil(n/width) for name,(m,n) in shapes.items()};reads=sum(tiles.values());modules=math.ceil(reads/16)
    g=geometry(tile_side=width)
    return dict(bank_width=width,phase_pixels_per_tile_side=width,weights=sum(m*n for m,n in shapes.values()),
                padded_matrix_weights=reads*width*width,gross_module_capacity_weights=modules*16*width*width,
                reads=reads,modules=modules,plates=4*modules,ADC_scalar_conversions=reads*width,
                control_tau=7*reads+32*len(shapes),gross_plate_area_m2=4*modules*g['plate_area_m2'],
                sum_bare_boxes_m3=modules*g['bare_module_box_m3'],bare_path_m=g['bare_gap_path_m'],
                qualification='Only width64 has compiled optical accuracy evidence; larger blocks, efficiency and padded modes remain unqualified')

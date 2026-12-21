"""Score future bench CSVs without re-fitting on held-out or transient data.

elapsed_ns is measured command-to-FULL-RESULT-ready time, including acquisition,
ADC and transport to the declared boundary. The earliest passing sample is only
the earliest TESTED time; it is not an unobserved continuous-time or p99 guarantee.
"""
from __future__ import annotations
import csv
from collections import defaultdict
import math
from pathlib import Path
import numpy as np
from .levers import fit_gain

FIELDS=("split","route","condition","repeat","elapsed_ns","vector_id",
        "output_channel","target","int4","measured")


def score_rows(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("no measurements")
    seen=set(); cal=defaultdict(list); ev=defaultdict(list); ids=defaultdict(set)
    channel_sets=defaultdict(set); canonical={}
    for r0 in rows:
        if any(k not in r0 or str(r0[k]).strip()=="" for k in FIELDS):
            raise ValueError("missing required CSV field")
        r=dict(r0)
        if r['split'] not in ('calibration','validation'):
            raise ValueError("split must be calibration or validation")
        if r['split']=='calibration' and r['condition']!='steady':
            raise ValueError("calibration must explicitly use steady-state measurements")
        for k in ('elapsed_ns','target','int4','measured'):
            r[k]=float(r[k])
            if not math.isfinite(r[k]):raise ValueError("non-finite measurement")
        if r['elapsed_ns']<0:raise ValueError("negative elapsed time")
        r['output_channel']=int(r['output_channel'])
        if r['output_channel']<0:raise ValueError("negative output channel")
        key=tuple(r[k] for k in FIELDS[:7])
        if key in seen:raise ValueError("duplicate measurement key; use distinct repeat IDs")
        seen.add(key);ids[r['split']].add(r['vector_id'])
        route=r['route']
        if r['split']=='calibration':
            cal[route].append(r);channel_sets[route].add(r['output_channel'])
        else:
            ev[(route,r['condition'],r['elapsed_ns'],r['repeat'])].append(r)
            target_key=(route,r['condition'],r['repeat'],r['vector_id'],r['output_channel'])
            target=(r['target'],r['int4'])
            if target_key in canonical and canonical[target_key]!=target:
                raise ValueError("target / INT4 changed across the same transition's delay sweep")
            canonical[target_key]=target
    if ids['calibration'] & ids['validation']:
        raise ValueError("calibration and validation vector IDs overlap")
    if not ev:raise ValueError("no validation measurements")
    gains={route:fit_gain([r['measured'] for r in rs],[r['target'] for r in rs]) for route,rs in cal.items()}
    shape=None; signatures={}; points=defaultdict(list)
    for (route,condition,t,repeat),rs in ev.items():
        if route not in gains:raise ValueError("route has no calibration")
        vectors=defaultdict(set)
        for r in rs:vectors[r['vector_id']].add(r['output_channel'])
        if any(ch!=channel_sets[route] for ch in vectors.values()):
            raise ValueError("partial output vector")
        sig=frozenset((r['vector_id'],r['output_channel']) for r in rs)
        sk=(route,condition,repeat)
        if sk in signatures and signatures[sk]!=sig:
            raise ValueError("validation vectors differ across tested delays")
        signatures[sk]=sig
        target=np.array([r['target'] for r in rs]);i4=np.array([r['int4'] for r in rs]);meas=np.array([r['measured'] for r in rs])
        den=np.linalg.norm(target)
        ref=np.linalg.norm(i4-target)
        if den<=0 or ref<=0:raise ValueError("nonzero target and nonzero INT4 reference error required")
        err=float(np.linalg.norm(gains[route]*meas-target)/den)
        points[(route,condition,t)].append(dict(repeat=repeat,error=err,int4_error=float(ref/den),ratio=float(err/(ref/den))))
    curves=defaultdict(list)
    expected_repeats={}
    for (route,condition,t),rs in sorted(points.items()):
        repeats=frozenset(r['repeat'] for r in rs);k=(route,condition)
        if k in expected_repeats and repeats!=expected_repeats[k]:raise ValueError("repeat IDs differ across tested delays")
        expected_repeats[k]=repeats
        ratios=[r['ratio'] for r in rs]
        curves[k].append(dict(elapsed_ns=t,repeat_count=len(rs),median_ratio=float(np.median(ratios)),
                              p95_ratio=float(np.quantile(ratios,.95)),max_ratio=max(ratios)))
    result=[]
    for (route,condition),curve in curves.items():
        qualifying={}
        for threshold in (1.,1.5):
            candidates=[p['elapsed_ns'] for i,p in enumerate(curve) if all(q['p95_ratio']<=threshold for q in curve[i:])]
            qualifying[str(threshold)]=min(candidates) if candidates else None
        result.append(dict(route=route,condition=condition,points=curve,earliest_tested_stable_time_ns=qualifying))
    return dict(evidence='supplied_measurements_not_independently_verified',calibration_gains=gains,curves=result,
                calibration_vector_count=len(ids['calibration']),validation_vector_count=len(ids['validation']),
                caveats=['CSV provenance and instrument calibration must be supplied separately.',
                         'p95 is descriptive across the supplied repeats, not a confidence bound.',
                         'No continuous-time settling or p99 guarantee is inferred between sampled delays.'])


def score_csv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return score_rows(list(csv.DictReader(f)))

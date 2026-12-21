"""Distinct weight-specific layers, globally unique routes and matched subsets."""
from itertools import combinations
from owc.packed_layer import packed_manifest


def projection_key(layer,name):return f'L{layer}_{name}'


def stack_manifest(shapes,bank_order=(15,14,16)):
    local=packed_manifest(shapes);result=[]
    for bank,layer in enumerate(bank_order):
        for tile in local:
            result.append(dict(tile,id=bank*len(local)+tile['id'],local_id=tile['id'],
                               module=bank*54+tile['module'],layer=layer,projection=tile['name'],
                               name=projection_key(layer,tile['name'])))
    return result


def layer_subsets(layers):
    layers=sorted(layers)
    return [list(s) for size in range(1,len(layers)+1) for s in combinations(layers,size)]


def subset_label(layers):return '+'.join(map(str,sorted(layers)))


def all_subset_gate(rows,subsets,repeats=3):
    decisions=[]
    for layers in subsets:
        label=subset_label(layers)
        baseline=[r for r in rows if r['kind']=='INT4' and r['subset']==label]
        optical=[r for r in rows if r['kind']=='primary' and r['subset']==label]
        complete=len(baseline)==1 and sorted(r['repeat'] for r in optical)==list(range(repeats))
        decisions.append(dict(subset=label,complete=complete,passes=bool(complete and all(r['ppl']<=baseline[0]['ppl'] for r in optical))))
    return decisions

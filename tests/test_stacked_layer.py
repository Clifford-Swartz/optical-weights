from owc.stacked_layer import stack_manifest,layer_subsets,all_subset_gate
from owc.packed_layer import packed_manifest

SHAPES=dict(q_proj=(576,576),k_proj=(192,576),v_proj=(192,576),o_proj=(576,576),gate_proj=(1536,576),up_proj=(1536,576),down_proj=(576,1536))


def test_global_route_coverage_and_exact_p2_prefix():
    rows=stack_manifest(SHAPES);old=packed_manifest(SHAPES)
    assert len(rows)==2592 and len({r['id'] for r in rows})==2592
    assert len({r['module'] for r in rows})==162
    for a,b in zip(rows[:864],old):
        assert all(a[k]==v for k,v in b.items() if k!='name')
        assert a['projection']==b['name'] and a['layer']==15
    for module in range(162):assert sorted(r['port'] for r in rows if r['module']==module)==list(range(16))


def test_subset_gate_uses_its_own_int4_and_every_repeat():
    sets=layer_subsets([14,15,16]);assert len(sets)==7
    rows=[dict(kind='INT4',subset='14',ppl=20,repeat=None)]
    rows+=[dict(kind='primary',subset='14',ppl=p,repeat=i) for i,p in enumerate([19,19,21])]
    assert not all_subset_gate(rows,[[14]])[0]['passes']
    rows[-1]['ppl']=19;assert all_subset_gate(rows,[[14]])[0]['passes']
    assert not all_subset_gate(rows[:-1],[[14]])[0]['complete']

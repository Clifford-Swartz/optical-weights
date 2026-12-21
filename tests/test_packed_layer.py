import pytest
from owc.packed_layer import packed_manifest,module_tiles


def test_full_layer_packing_is_bijective_and_keeps_the_existing_anchor():
    shapes={'q_proj':[576,576],'k_proj':[192,576],'v_proj':[192,576],'o_proj':[576,576],
            'gate_proj':[1536,576],'up_proj':[1536,576],'down_proj':[576,1536]}
    manifest=packed_manifest(shapes)
    assert sorted(t['id'] for t in manifest)==list(range(864))
    assert len({(t['module'],t['port']) for t in manifest})==864
    assert [t['id'] for t in module_tiles(manifest,0)]==[r*9+c for r in range(4) for c in range(4)]
    assert all(len(module_tiles(manifest,i))==16 for i in range(54))
    with pytest.raises(ValueError):module_tiles(manifest,54)

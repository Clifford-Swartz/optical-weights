"""P2 deterministic packing of all layer-15 masks into complete 4x4 modules."""
from owc.layer_tiles import tile_manifest


def packed_manifest(shapes):
    tiles=tile_manifest(shapes)
    if len(tiles)!=864:raise ValueError('P2 is pinned to the complete 864-tile layer')
    anchor=[r*9+c for r in range(4) for c in range(4)]
    order=anchor+[i for i in range(len(tiles)) if i not in anchor]
    if len(order)%16:raise ValueError('complete modules required')
    rows=[]
    for slot,i in enumerate(order):rows.append(dict(tiles[i],module=slot//16,port=slot%16))
    return rows


def module_tiles(manifest,module):
    rows=sorted([r for r in manifest if r['module']==module],key=lambda r:r['port'])
    if len(rows)!=16 or [r['port'] for r in rows]!=list(range(16)):raise ValueError('incomplete packed module')
    return rows

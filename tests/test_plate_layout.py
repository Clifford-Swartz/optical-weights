import numpy as np
import pytest
from owc.plate_layout import packed_centres,modular_centres,local_sheet_shifts


def test_local_sampler_matches_global_sheet_transform():
    rng=np.random.default_rng(3);centres=rng.normal(size=(7,2))*1000;shifts=rng.normal(size=(4,2));angles=rng.normal(size=4)*.01
    local=local_sheet_shifts(centres,shifts,angles)
    for i,Ryx in enumerate(centres):
        for k,theta in enumerate(angles):
            p=rng.normal(size=2)*30;rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            # xy vectors and a row-vector inverse rotation.
            direct=(Ryx[::-1]+p-shifts[k,::-1])@rotation-Ryx[::-1]
            through_local=(p-local[i,k,::-1])@rotation
            np.testing.assert_allclose(direct,through_local,atol=1e-12,rtol=1e-12)


def test_packed_plate_rotation_amplifies_outer_tile_translation():
    centres=packed_centres();assert centres.shape==(864,2)
    local=local_sheet_shifts(centres,np.zeros((1,2)),np.array([.00025]))
    assert np.max(np.abs(local))>.45  # versus nominal individual translation of .03125 phase pixels
    zero=local_sheet_shifts(centres,[[.01,-.02]],[0.])
    np.testing.assert_allclose(zero,np.broadcast_to([[[.01,-.02]]],(864,1,2)))
    with pytest.raises(ValueError):packed_centres(count=0)


def test_modules_limit_the_rotation_lever_arm():
    small=modular_centres(side=4);large=packed_centres()
    assert np.max(np.abs(small))==192 and np.max(np.abs(large))==1856
    np.testing.assert_array_equal(small[:16],small[16:32])
    with pytest.raises(ValueError):modular_centres(side=0)

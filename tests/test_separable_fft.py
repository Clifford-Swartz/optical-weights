import torch
from owc.propagate import propagate_segment,transfer_function
from owc.separable_fft import propagate_segment_separable
from owc.host_kernel_fft import HostKernel,propagate_segment_host_kernel


def test_separable_propagation_same_padding_kernel_and_crop():
    torch.manual_seed(5)
    for dtype in [torch.complex64,torch.complex128]:
        H=transfer_function(1056,1e-6,.0002,532e-9,dtype=dtype)
        for inside,outside in [(None,None),((5,1045,7,1050),(8,1047,6,1055)),((5,1045,7,1050),None)]:
            shape=(1056,1056) if inside is None else (inside[1]-inside[0],inside[3]-inside[2])
            u=torch.randn(2,*shape,dtype=dtype);saved=u.clone()
            actual=propagate_segment_separable(u,H,1056,inside,outside)
            expected=propagate_segment(u,H,1056,inside,outside)
            torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6 if dtype==torch.complex64 else 1e-13)
            host=propagate_segment_host_kernel(u,HostKernel(H).to('cpu'),1056,inside,outside)
            torch.testing.assert_close(host,expected,rtol=1e-5,atol=1e-6 if dtype==torch.complex64 else 1e-13)
            assert torch.equal(u,saved)

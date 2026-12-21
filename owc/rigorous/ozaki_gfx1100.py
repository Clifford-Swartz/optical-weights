"""Bare-metal RDNA3 (gfx1100) Wave32 INT8-WMMA Ozaki-II FP64 (DGEMM) & complex128 (2M-ZGEMM / ZINV).

Loads ``_ozaki2_gfx1100.so`` (built by ``csrc/build_ozaki2_gfx1100.sh``) via ``ctypes`` and executes
exact modular INT8 WMMA slices + 128-bit Chinese Remainder Theorem reconstruction directly on the
current PyTorch HIP stream using PyTorch's caching allocator for all scratch buffers.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
from torch import Tensor

__all__ = [
    "OZAKI_NUM_MOD",
    "OZAKI_MIN_DIM",
    "OzakiSliceA",
    "OzakiSliceB",
    "ozaki_available",
    "ozaki_slice_a",
    "ozaki_slice_b",
    "ozaki_dgemm",
    "ozaki_zgemm",
    "ozaki_matmul",
    "ozaki_zinv",
]

OZAKI_NUM_MOD = 15
OZAKI_MIN_DIM = 128
OZAKI_ZINV_MIN_DIM = 192

_SO_PATH = Path(__file__).resolve().parent / "_ozaki2_gfx1100.so"
_LIB: Optional[ctypes.CDLL] = None
_LIB_TRIED = False
_ARCH_OK: Dict[int, bool] = {}
_WS_CACHE: Dict[int, Tensor] = {}


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _load_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    if not _SO_PATH.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(_SO_PATH))
        c_vp = ctypes.c_void_p
        c_i = ctypes.c_int
        c_sz = ctypes.c_size_t

        lib.ozaki2_init.argtypes = []
        lib.ozaki2_init.restype = c_i

        lib.ozaki2_workspace_bytes_d.argtypes = [c_i, c_i, c_i]
        lib.ozaki2_workspace_bytes_d.restype = c_sz
        lib.ozaki2_workspace_bytes_z.argtypes = [c_i, c_i, c_i]
        lib.ozaki2_workspace_bytes_z.restype = c_sz

        lib.ozaki2_slice_a_d.argtypes = [c_vp, c_i, c_i, c_vp, c_vp, c_vp]
        lib.ozaki2_slice_a_d.restype = c_i
        lib.ozaki2_slice_b_d.argtypes = [c_vp, c_i, c_i, c_vp, c_vp, c_vp]
        lib.ozaki2_slice_b_d.restype = c_i
        lib.ozaki2_gemm_sliced_d.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_vp]
        lib.ozaki2_gemm_sliced_d.restype = c_i
        lib.ozaki2_dgemm.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_i, c_vp, c_sz, c_vp]
        lib.ozaki2_dgemm.restype = c_i

        lib.ozaki2_slice_a_z.argtypes = [c_vp, c_i, c_i, c_vp, c_vp, c_vp]
        lib.ozaki2_slice_a_z.restype = c_i
        lib.ozaki2_slice_b_z.argtypes = [c_vp, c_i, c_i, c_vp, c_vp, c_vp]
        lib.ozaki2_slice_b_z.restype = c_i
        lib.ozaki2_gemm_sliced_z.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_vp]
        lib.ozaki2_gemm_sliced_z.restype = c_i
        lib.ozaki2_zgemm.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_i, c_vp, c_sz, c_vp]
        lib.ozaki2_zgemm.restype = c_i

        _LIB = lib
    except OSError:
        _LIB = None
    return _LIB


def ozaki_available(device: Union[str, torch.device, None] = None) -> bool:
    """True when running on an RDNA3 ``gfx110*`` GPU with ``_ozaki2_gfx1100.so`` loaded."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    ok = _ARCH_OK.get(idx)
    if ok is None:
        arch = getattr(torch.cuda.get_device_properties(idx), "gcnArchName", "")
        ok = str(arch).startswith("gfx110") and (_load_lib() is not None)
        if ok:
            with torch.cuda.device(idx):
                ok = (_LIB.ozaki2_init() == 0)  # type: ignore[union-attr]
        _ARCH_OK[idx] = ok
    return ok


def _get_workspace(dev: torch.device, nbytes: int) -> Tensor:
    idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    buf = _WS_CACHE.get(idx)
    if buf is None or buf.numel() < nbytes:
        # Allocate with 12.5% headroom to avoid re-allocating on nearby sizes
        alloc = max(nbytes, (nbytes * 9) // 8)
        buf = torch.empty(alloc, dtype=torch.uint8, device=torch.device("cuda", idx))
        _WS_CACHE[idx] = buf
    return buf


def _stream_ptr(dev: torch.device) -> int:
    return int(torch.cuda.current_stream(dev).cuda_stream)


@dataclass
class OzakiSliceA:
    """Pre-sliced left operand ``A`` (shape ``(M, K)``) for repeated ``A @ B_i`` multiplies."""

    M: int
    K: int
    dtype: torch.dtype
    device: torch.device
    sft: Tensor
    tiles: Tensor


@dataclass
class OzakiSliceB:
    """Pre-sliced right operand ``B`` (shape ``(K, N)``) for repeated ``A_i @ B`` multiplies."""

    K: int
    N: int
    dtype: torch.dtype
    device: torch.device
    sft: Tensor
    tiles: Tensor


def ozaki_slice_a(A: Tensor) -> OzakiSliceA:
    """Pre-slice 2-D ``float64`` or ``complex128`` CUDA matrix ``A`` as a left GEMM operand."""
    if A.ndim != 2 or A.dtype not in (torch.float64, torch.complex128):
        raise ValueError(f"expected 2-D float64 or complex128 tensor, got {A.shape} {A.dtype}")
    if not ozaki_available(A.device):
        raise RuntimeError(f"Ozaki-II gfx1100 kernel unavailable on {A.device}")
    Ac = A.contiguous()
    M, K = int(Ac.shape[0]), int(Ac.shape[1])
    M16, K16 = (M + 15) >> 4, (K + 15) >> 4
    planes = (2 * OZAKI_NUM_MOD) if Ac.is_complex() else OZAKI_NUM_MOD
    sft = torch.empty(M, dtype=torch.int16, device=Ac.device)
    tiles = torch.empty(planes * M16 * K16 * 256, dtype=torch.int8, device=Ac.device)
    lib = _load_lib()
    assert lib is not None
    fn = lib.ozaki2_slice_a_z if Ac.is_complex() else lib.ozaki2_slice_a_d
    with torch.cuda.device(Ac.device):
        rc = fn(Ac.data_ptr(), M, K, sft.data_ptr(), tiles.data_ptr(), _stream_ptr(Ac.device))
    if rc != 0:
        raise RuntimeError(f"ozaki2_slice_a failed with status {rc}")
    return OzakiSliceA(M=M, K=K, dtype=Ac.dtype, device=Ac.device, sft=sft, tiles=tiles)


def ozaki_slice_b(B: Tensor) -> OzakiSliceB:
    """Pre-slice 2-D ``float64`` or ``complex128`` CUDA matrix ``B`` as a right GEMM operand."""
    if B.ndim != 2 or B.dtype not in (torch.float64, torch.complex128):
        raise ValueError(f"expected 2-D float64 or complex128 tensor, got {B.shape} {B.dtype}")
    if not ozaki_available(B.device):
        raise RuntimeError(f"Ozaki-II gfx1100 kernel unavailable on {B.device}")
    Bc = B.contiguous()
    K, N = int(Bc.shape[0]), int(Bc.shape[1])
    N16, K16 = (N + 15) >> 4, (K + 15) >> 4
    planes = (2 * OZAKI_NUM_MOD) if Bc.is_complex() else OZAKI_NUM_MOD
    sft = torch.empty(N, dtype=torch.int16, device=Bc.device)
    tiles = torch.empty(planes * N16 * K16 * 256, dtype=torch.int8, device=Bc.device)
    lib = _load_lib()
    assert lib is not None
    fn = lib.ozaki2_slice_b_z if Bc.is_complex() else lib.ozaki2_slice_b_d
    with torch.cuda.device(Bc.device):
        rc = fn(Bc.data_ptr(), K, N, sft.data_ptr(), tiles.data_ptr(), _stream_ptr(Bc.device))
    if rc != 0:
        raise RuntimeError(f"ozaki2_slice_b failed with status {rc}")
    return OzakiSliceB(K=K, N=N, dtype=Bc.dtype, device=Bc.device, sft=sft, tiles=tiles)


def ozaki_dgemm(A: Tensor, B: Tensor, *, out: Optional[Tensor] = None) -> Tensor:
    """Exact modular Ozaki-II ``FP64`` matrix multiply ``A @ B`` on ``gfx1100``."""
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
        raise ValueError(f"incompatible 2-D shapes {A.shape} and {B.shape}")
    if A.dtype != torch.float64 or B.dtype != torch.float64:
        raise ValueError(f"expected float64 tensors, got {A.dtype} and {B.dtype}")
    M, K = int(A.shape[0]), int(A.shape[1])
    N = int(B.shape[1])
    if M == 0 or N == 0 or K == 0 or K > 131072 or not ozaki_available(A.device) or min(M, N, K) < OZAKI_MIN_DIM:
        return torch.matmul(A, B, out=out) if out is not None else torch.matmul(A, B)
    Ac = A.contiguous()
    Bc = B.contiguous()
    C = out if (out is not None and out.is_contiguous() and out.shape == (M, N)) else torch.empty(
        (M, N), dtype=torch.float64, device=Ac.device
    )
    lib = _load_lib()
    assert lib is not None
    need = int(lib.ozaki2_workspace_bytes_d(M, N, K))
    ws = _get_workspace(Ac.device, need)
    with torch.cuda.device(Ac.device):
        rc = lib.ozaki2_dgemm(
            Ac.data_ptr(), Bc.data_ptr(), C.data_ptr(),
            M, N, K, ws.data_ptr(), need, _stream_ptr(Ac.device),
        )
    if rc != 0:
        raise RuntimeError(f"ozaki2_dgemm failed with status {rc}")
    if out is not None and out is not C:
        out.copy_(C)
        return out
    return C


def ozaki_zgemm(A: Tensor, B: Tensor, *, out: Optional[Tensor] = None) -> Tensor:
    """Exact modular Caday-2M Ozaki-II ``complex128`` matrix multiply ``A @ B`` on ``gfx1100``."""
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
        raise ValueError(f"incompatible 2-D shapes {A.shape} and {B.shape}")
    if A.dtype != torch.complex128 or B.dtype != torch.complex128:
        raise ValueError(f"expected complex128 tensors, got {A.dtype} and {B.dtype}")
    M, K = int(A.shape[0]), int(A.shape[1])
    N = int(B.shape[1])
    if M == 0 or N == 0 or K == 0 or K > 131072 or not ozaki_available(A.device) or min(M, N, K) < OZAKI_MIN_DIM:
        return torch.matmul(A, B, out=out) if out is not None else torch.matmul(A, B)
    Ac = A.contiguous()
    Bc = B.contiguous()
    C = out if (out is not None and out.is_contiguous() and out.shape == (M, N)) else torch.empty(
        (M, N), dtype=torch.complex128, device=Ac.device
    )
    lib = _load_lib()
    assert lib is not None
    need = int(lib.ozaki2_workspace_bytes_z(M, N, K))
    ws = _get_workspace(Ac.device, need)
    with torch.cuda.device(Ac.device):
        rc = lib.ozaki2_zgemm(
            Ac.data_ptr(), Bc.data_ptr(), C.data_ptr(),
            M, N, K, ws.data_ptr(), need, _stream_ptr(Ac.device),
        )
    if rc != 0:
        raise RuntimeError(f"ozaki2_zgemm failed with status {rc}")
    if out is not None and out is not C:
        out.copy_(C)
        return out
    return C


def ozaki_matmul(
    A: Union[Tensor, OzakiSliceA],
    B: Union[Tensor, OzakiSliceB],
    *,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Matrix multiply supporting raw ``Tensor``s or pre-sliced ``OzakiSliceA`` / ``OzakiSliceB`` operands."""
    if isinstance(A, Tensor) and isinstance(B, Tensor):
        if A.dtype == torch.complex128 and B.dtype == torch.complex128:
            return ozaki_zgemm(A, B, out=out)
        if A.dtype == torch.float64 and B.dtype == torch.float64:
            return ozaki_dgemm(A, B, out=out)
        return torch.matmul(A, B, out=out) if out is not None else torch.matmul(A, B)

    dt = A.dtype
    dev = A.device
    if B.dtype != dt or B.device != dev:
        raise ValueError("A and B must share dtype and device")
    is_cplx = (dt == torch.complex128)
    planes = (2 * OZAKI_NUM_MOD) if is_cplx else OZAKI_NUM_MOD
    u_elem = 2 if is_cplx else 1

    M = A.M if isinstance(A, OzakiSliceA) else int(A.shape[0])
    K = A.K if isinstance(A, OzakiSliceA) else int(A.shape[1])
    Kb = B.K if isinstance(B, OzakiSliceB) else int(B.shape[0])
    N = B.N if isinstance(B, OzakiSliceB) else int(B.shape[1])
    if K != Kb:
        raise ValueError(f"inner dimensions do not match: {K} vs {Kb}")

    M16, N16, K16 = (M + 15) >> 4, (N + 15) >> 4, (K + 15) >> 4
    ws_need = _align256(OZAKI_NUM_MOD * M * N * u_elem)
    off_sft_a = off_tiles_a = off_sft_b = off_tiles_b = 0
    if isinstance(A, Tensor):
        off_sft_a = ws_need
        ws_need += _align256(M * 2)
        off_tiles_a = ws_need
        ws_need += _align256(planes * M16 * K16 * 256)
    if isinstance(B, Tensor):
        off_sft_b = ws_need
        ws_need += _align256(N * 2)
        off_tiles_b = ws_need
        ws_need += _align256(planes * N16 * K16 * 256)

    ws = _get_workspace(dev, ws_need)
    base_ptr = ws.data_ptr()
    u_ptr = base_ptr
    lib = _load_lib()
    assert lib is not None
    stream = _stream_ptr(dev)

    with torch.cuda.device(dev):
        if isinstance(A, Tensor):
            Ac = A.contiguous()
            sft_a_ptr = base_ptr + off_sft_a
            tiles_a_ptr = base_ptr + off_tiles_a
            fn_a = lib.ozaki2_slice_a_z if is_cplx else lib.ozaki2_slice_a_d
            rc = fn_a(Ac.data_ptr(), M, K, sft_a_ptr, tiles_a_ptr, stream)
            if rc != 0:
                raise RuntimeError(f"ozaki2_slice_a failed with status {rc}")
        else:
            sft_a_ptr = A.sft.data_ptr()
            tiles_a_ptr = A.tiles.data_ptr()

        if isinstance(B, Tensor):
            Bc = B.contiguous()
            sft_b_ptr = base_ptr + off_sft_b
            tiles_b_ptr = base_ptr + off_tiles_b
            fn_b = lib.ozaki2_slice_b_z if is_cplx else lib.ozaki2_slice_b_d
            rc = fn_b(Bc.data_ptr(), K, N, sft_b_ptr, tiles_b_ptr, stream)
            if rc != 0:
                raise RuntimeError(f"ozaki2_slice_b failed with status {rc}")
        else:
            sft_b_ptr = B.sft.data_ptr()
            tiles_b_ptr = B.tiles.data_ptr()

        C = out if (out is not None and out.is_contiguous() and out.shape == (M, N)) else torch.empty(
            (M, N), dtype=dt, device=dev
        )
        fn_g = lib.ozaki2_gemm_sliced_z if is_cplx else lib.ozaki2_gemm_sliced_d
        rc = fn_g(sft_a_ptr, tiles_a_ptr, sft_b_ptr, tiles_b_ptr, u_ptr, C.data_ptr(), M, N, K, stream)
        if rc != 0:
            raise RuntimeError(f"ozaki2_gemm_sliced failed with status {rc}")

    if out is not None and out is not C:
        out.copy_(C)
        return out
    return C


def ozaki_zinv(A: Tensor) -> Tensor:
    """High-throughput ``complex128`` matrix inverse on ``gfx1100``.

    Row-equilibrates ``A`` to unit infinity-norm per row, computes a ``1:1``-rate ``complex64`` LU seed
    ``X_0``, and polishes to full ``complex128`` machine precision (``~1e-15``) using cubic/quadratic
    Newton-Schulz steps powered by ``ozaki_zgemm`` (reusing a single pre-sliced ``A``). Automatically
    falls back to pivoted ``torch.linalg.inv`` if ``A`` is near-singular in single precision.
    """
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"expected square 2-D matrix, got {A.shape}")
    N = int(A.shape[0])
    if A.dtype != torch.complex128 or N < OZAKI_ZINV_MIN_DIM or not ozaki_available(A.device):
        return torch.linalg.inv(A)

    row_max = A.abs().amax(dim=1)
    r_min_ok = bool((row_max > 0.0).all() and torch.isfinite(row_max).all())
    if not r_min_ok:
        return torch.linalg.inv(A)

    # Power-of-two row equilibration preserves exact mantissa bits of A!
    _, exp2 = torch.frexp(row_max)
    scale = torch.ldexp(torch.ones_like(row_max), -exp2)
    A_eq = A * scale[:, None]

    try:
        X = torch.linalg.inv(A_eq.to(torch.complex64)).to(torch.complex128)
    except RuntimeError:
        return torch.linalg.inv(A)

    A_sl = ozaki_slice_a(A_eq)
    R = -ozaki_matmul(A_sl, X)
    R.diagonal().add_(1.0)
    err = float(R.abs().sum(dim=1).amax().item())
    if not (err < 0.25):  # catches NaN, Inf, and severely ill-conditioned matrices
        return torch.linalg.inv(A)

    # Cubic step: X <- X (I + R + R^2)  =>  new residual = R^3
    R2 = ozaki_zgemm(R, R)
    P = R + R2
    P.diagonal().add_(1.0)
    X = ozaki_zgemm(X, P)
    est = err ** 3

    # Additional cubic / quadratic polish steps when kappa(A) > ~300
    iters = 0
    while est > 1e-14 and iters < 3:
        iters += 1
        R = -ozaki_matmul(A_sl, X)
        R.diagonal().add_(1.0)
        new_err = float(R.abs().sum(dim=1).amax().item())
        if not (new_err < err):
            return torch.linalg.inv(A)
        err = new_err
        if err <= 1e-14:
            break
        if err <= 3e-8:
            # One quadratic step suffices: (3e-8)^2 < 1e-15
            R.diagonal().add_(1.0)
            X = ozaki_zgemm(X, R)
            break
        R2 = ozaki_zgemm(R, R)
        P = R + R2
        P.diagonal().add_(1.0)
        X = ozaki_zgemm(X, P)
        est = err ** 3

    return X * scale[None, :]

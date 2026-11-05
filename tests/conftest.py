"""Shared fixtures for the core-physics tests (propagation, encoder/detector, system).

* ``device``: parametrises a test over CPU and, when present, the ROCm GPU (exposed as "cuda").
* ``make_cfg``: factory for tiny ``OpticsConfig`` objects (complex128 by default, so identities can be
  checked to ~1e-12).
* ``gen``: a seeded CPU ``torch.Generator``; every test is also seeded through ``torch.manual_seed``.
"""
from __future__ import annotations

from typing import Callable

import pytest
import torch

from owc.config import OpticsConfig

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(autouse=True)
def _seed_everything():
    torch.manual_seed(1234)
    yield


@pytest.fixture(params=DEVICES)
def device(request) -> torch.device:
    return torch.device(request.param)


@pytest.fixture
def make_cfg() -> Callable[..., OpticsConfig]:
    def _make(**overrides) -> OpticsConfig:
        base = dict(P=8, K=2, oversample=2, pad_factor=2, levels=0, dtype="complex128", d_rel=0.5,
                    pitch_wl=4.0)
        base.update(overrides)
        return OpticsConfig(**base)

    return _make


@pytest.fixture
def gen() -> torch.Generator:
    return torch.Generator().manual_seed(0)

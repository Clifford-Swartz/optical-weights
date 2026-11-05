"""Rigorous (RCWA) validity checks of the scalar thin-element pixel model (plan section 8.3).

* ``owc.rigorous.rcwa``: torcwa-based RCWA of multilevel relief (exact pixel Fourier coefficients, Li's
  factorisation, GPU eigen-decomposition-free layer solver), analytic thin-film references, materials.
* ``owc.rigorous.plate_model``: TEA-vs-RCWA order-amplitude comparison, linear pixel models (per-level slab
  transmission + coupling kernel), the multislice relief model, ``make_plate_fn`` / ``rigorous_draw`` for
  ``DeviceDraw.plate_fn`` injection into the scalar system.
* ``owc.rigorous.pitch_check``: CLI ``python -m owc.rigorous.pitch_check`` -> ``reports/rigorous_pitch.md``.

Submodules are imported lazily (``torcwa`` is an optional dependency).
"""

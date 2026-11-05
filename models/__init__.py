"""Hugging Face model plumbing for the optical weight compiler.

* ``models.extract``: model registry, weight range reads (incl. FP8 / MXFP4 dequantisation), WikiText-2
  tokens, activation capture and cache (``data/acts/``), activation statistics. CLI:
  ``python -m models.extract --model smollm2 --layers 0 15 29``.
* ``models.swap``: ``MatrixLinear``, ``OpticalLinear``, ``swap_layer`` / ``restore_layer``, ``perplexity``.
  CLI: ``python -m models.swap baselines --layers 0 15 29``.

Nothing heavy is imported here; transformers / datasets are imported inside functions.
"""

__all__ = ["extract", "swap"]

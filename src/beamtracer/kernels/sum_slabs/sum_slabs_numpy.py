"""The NumPy version of the ``sum_slabs`` kernel, for machines without Pyccel.

The same arguments and results as ``sum_slabs_pyccel.py``.
"""

from __future__ import annotations

import numpy as np


def sum_slabs(slabs: np.ndarray, num_threads: int, total: np.ndarray) -> None:
    """Set ``total`` to the sum of ``slabs`` over its first axis (``num_threads`` unused)."""
    np.sum(slabs, axis=0, out=total)

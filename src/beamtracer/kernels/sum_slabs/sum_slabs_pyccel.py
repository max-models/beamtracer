"""The Pyccel version (CPU) of the ``sum_slabs`` kernel of the ion-optics tracer.

``sum_slabs_cuda.cu`` next to this file is the CUDA version (GPU) and
``sum_slabs_numpy.py`` the version for machines without Pyccel, all with the same
arguments; the tracers call it after a trace.
"""

# mypy: ignore-errors


def sum_slabs(slabs: "float[:,:]", num_threads: int, total: "float[:]") -> None:
    """Set ``total`` ``(n,)`` to the sum of ``slabs`` ``(threads, n)`` over its first axis.

    The entries go to ``num_threads`` threads in blocks that fit the cache; every entry is
    summed in the order of the slabs, so the result does not depend on ``num_threads``.
    """
    n = slabs.shape[1]
    n_slabs = slabs.shape[0]
    block = 2048
    n_blocks = (n + block - 1) // block
    # fmt: off
    #$ omp parallel for schedule(static) num_threads(num_threads) private(low, high, s, i)
    # fmt: on
    for b in range(n_blocks):
        low = b * block
        high = low + block
        if high > n:
            high = n
        for i in range(low, high):
            total[i] = 0.0
        for s in range(n_slabs):
            for i in range(low, high):
                total[i] += slabs[s, i]

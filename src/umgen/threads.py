"""Pin numerical libraries to one thread per process.

Must be imported before numpy or torch. Measured on a 4-core machine: with unpinned OpenBLAS the
same 8 relaxations took 105 s instead of 61 s, because every worker process spawned its own
thread pool. Set ``UMGEN_THREADS`` to override (for example when running a single process).
"""
import os

_N = os.environ.get("UMGEN_THREADS", "1")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _N)

"""umgen: seeded random generator of hypothetical inorganic compounds.

Importing this package pins BLAS/OpenMP to one thread per process (see ``umgen.threads``),
because relaxations are run in several worker processes and oversubscription was measured
to nearly double the wall time.
"""
from . import threads as _threads  # noqa: F401  (must run before numpy/torch are imported)

__version__ = "0.1.0"

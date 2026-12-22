"""Classical reference solvers, majorant functionals and anchors for C1-C6.

CPU only (numpy/scipy).  The solvers return conforming reconstructions that
are certified with the same majorant functionals as the surrogate; they serve
as anchors inside SA-CPITR (`src/sa_cpitr/`) and as ground truth / reference
optima in the analysis.
"""
from .cases import ALL_CASES  # noqa: F401
from .anchors import Anchor, make_anchor, anchored_gradient  # noqa: F401

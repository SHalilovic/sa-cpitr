"""SA-CPITR: the solver-assisted layer on top of the PINN-based CPITR method.

Provides solve accounting and event monitors (`ledger`), anchors and anchored
certificates (`hybrid_cert`), surrogate probes on the solver grid (`probes`),
the case-configuration reader (`case_config`) and the SA-CPITR loop
(`run_hybrid`).  The reference solvers themselves live in `src/solvers/`.
"""
from .ledger import SolveLedger, RaceMonitor, NoiseMonitor, GainDiscipline  # noqa: F401
from .hybrid_cert import AnchorStore, HybridCase, hybrid_certificate, case_key_of  # noqa: F401

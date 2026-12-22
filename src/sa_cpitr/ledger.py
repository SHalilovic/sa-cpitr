"""Solve accounting and event detection for SA-CPITR.

Everything here is pure bookkeeping over computable quantities: no PDE, no
network, no torch.  It is the part of the algorithm the solve-complexity
theorem talks about, so it is kept separate and unit-testable.  Used by the
SA-CPITR loop in sa_cpitr/run_hybrid.py.

Roles of a solve event (as defined in the paper):
  R1  recentering        state solve only        <- noise streak
  R2  gradient anchoring state + tangent solves  <- lost race / stalled collapse
  R3  terminal certification (state + tangents, possibly refined mesh) <- shortfall
  R4  surrogate refresh (reuses an existing solve; costs no new solve)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


# --------------------------------------------------------------------- ledger
@dataclass
class SolveLedger:
    """Counts PDE solves by role, and enforces the global budget."""
    budget: int = 5
    n_state: int = 0
    n_tangent: int = 0
    by_role: dict = field(default_factory=lambda: {"R1": 0, "R2": 0, "R3": 0,
                                                   "R4": 0})
    events: List[dict] = field(default_factory=list)

    @property
    def spent(self) -> int:
        """Budget is counted in ANCHOR-CREATING solve events, not in linear
        algebra: one R2 event is one event even though it solves p tangents."""
        return sum(self.by_role[r] for r in ("R1", "R2", "R3"))

    def remaining(self) -> int:
        return max(0, self.budget - self.spent)

    def can_spend(self) -> bool:
        return self.remaining() > 0

    def record(self, role: str, k: int, p: int, note: str = "",
               **extra) -> None:
        self.by_role[role] = self.by_role.get(role, 0) + 1
        if role in ("R2", "R3"):
            self.n_state += 1
            self.n_tangent += p
        elif role == "R1":
            self.n_state += 1
        self.events.append(dict(role=role, k=int(k), note=note, **extra))

    def summary(self) -> dict:
        return dict(solve_budget=self.budget, solves_spent=self.spent,
                    solves_by_role=dict(self.by_role),
                    n_state_solves=self.n_state,
                    n_tangent_solves=self.n_tangent,
                    solve_events=self.events)


# ---------------------------------------------------------------- race test E1
class RaceMonitor:
    """The deficit race behind E1: the deficit d = eta_g/threshold rises for
    `patience` consecutive iterations while the gate is still violated after
    the refinement budget -- refinement is losing the race against the demand.

    The caller decides the regime (--e1_guard).  'race' passes
    in_regime = (stall and not last_accepted): dimensionless, matching the
    race test of the paper; false positives near convergence are excluded
    because the terminal-refinement branch and E4 own the regime
    chi <= chi_frac*tol, and the floored gate bounds the demand from below.
    'legacy' additionally requires Delta < chi (the regime guard used in the
    main campaign; it compares a length in control space with a gradient
    norm, so it is not dimensionless).
    """

    def __init__(self, patience: int = 2):
        self.patience = int(patience)
        self.prev: Optional[float] = None
        self.rises = 0
        self.history: List[float] = []

    def reset(self) -> None:
        self.prev = None
        self.rises = 0

    def update(self, deficit: float, in_regime: bool) -> bool:
        """Returns True when the race is declared lost."""
        if not in_regime:
            self.reset()
            return False
        self.history.append(float(deficit))
        if self.prev is not None and deficit > self.prev:
            self.rises += 1
        elif self.prev is not None:
            self.rises = 0
        self.prev = float(deficit)
        return self.rises >= self.patience


# ------------------------------------------------------------ noise streak E2
class NoiseMonitor:
    """Counts consecutive certificate-width-dominated rejections.

    A rejection is noise-dominated when the surrogate's own decrease was
    acceptable (rho_raw >= eta1) but the certified decrease was not
    (rho < eta1): the step is fine, the BOUND is too coarse.  A run of them is
    the signal that a recentering solve (R1) will pay for itself.
    """

    def __init__(self, streak: int = 2):
        self.need = int(streak)
        self.count = 0

    def update(self, noise_reject: bool, accepted: bool) -> bool:
        if accepted:
            self.count = 0
            return False
        if noise_reject:
            self.count += 1
        else:
            self.count = 0
        return self.count >= self.need


# ------------------------------------------------------------ gain discipline
class GainDiscipline:
    """Each committed solve at a control must improve the quantity it targets
    by at least a factor theta, or the role is disabled at that control.

    This is what turns 'spend a solve' into a geometric process and gives the
    solve-complexity bound its logarithmic form; without it a trigger could
    fire forever without progress.
    """

    def __init__(self, theta: float = 0.5):
        self.theta = float(theta)
        self.last = {}
        self.disabled = set()

    @staticmethod
    def _key(role: str, c) -> tuple:
        return (role, tuple(round(float(v), 12) for v in c))

    def is_disabled(self, role: str, c) -> bool:
        return self._key(role, c) in self.disabled

    def check(self, role: str, c, value: float) -> bool:
        """Record `value` for (role, c); return True if the gain was met."""
        key = self._key(role, c)
        prev = self.last.get(key)
        self.last[key] = float(value)
        if prev is None:
            return True
        ok = float(value) <= self.theta * prev
        if not ok:
            self.disabled.add(key)
        return ok

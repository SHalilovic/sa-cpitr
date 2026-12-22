"""Futility-count fix for SA-CPITR: load the patched loop in place of the supplement's.

The defect.  The futility rule of the loop (implementation layer, (H3) of the paper)
stops a run when the projected number of iterations needed to close the gradient gate
has exceeded a budget for `--stall_patience` consecutive iterations; the count is the
local variable `streak` of `run_sa_cpitr`.  When the futility rule fires, the
budget-first rule first spends the gradient anchor the budget still allows and, if the
run continues, sets `streak = 0`.  The three other places that enter Mode A from
surrogate mode do not restart the count:

  E1 (lost race)      runs after the count is updated and before the futility test of
                      the same iteration; the run enters Mode A and recertifies, and the
                      futility test then fires on the count accumulated before the entry.
                      Budget-first has nothing to offer while Mode A is active, so the
                      run stops before its first Mode A step (arm on), or spends a second
                      gradient anchor at the same centre (arm off of the forks).
  E3 (stalled collapse) and the value-dead-zone budget-first entry: the count carries
                      over into the next iteration in the same way.

The fix (supplement_patch/run_hybrid.py, diff in supplement_patch/run_hybrid.diff):
`streak = 0` after each of these three Mode A entries, as after the budget-first solve of
the futility rule; in the E1 branch also `mode` is updated, so that the log row of the
entry iteration carries the mode in which its step is computed (the budget-first branch
does the same; `mode` is only a log label).  `streak` is read only by the futility test,
so a run in which no futility test fires after such an entry is unchanged.

install() checks the hashes of the supplement's file and of the patched file and puts an
import hook first on sys.meta_path that serves the patched file for the module name
`sa_cpitr.run_hybrid`.  Nothing is imported by install(): the drivers import the loop at
the same point as in the earlier forks (run_campaign.py and run_ood.py import
`run_sa_cpitr` inside main), so the order of imports and of the torch and BLAS settings
is unchanged.  verify_loaded() confirms after the run which file the loop came from.
"""
from __future__ import annotations

import hashlib
import importlib.abc
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PATCHED = os.path.join(HERE, "supplement_patch", "run_hybrid.py")
DIFF = os.path.join(HERE, "supplement_patch", "run_hybrid.diff")
# sha256 of src/sa_cpitr/run_hybrid.py of the submitted supplement (all earlier forks ran it)
ORIGINAL_SHA256 = "6cc14eee36ea09b6189b76f84766e13bfe765785b4d7a2aaf8fe031a2a0b733f"
PATCHED_SHA256 = "fb5d4fa107df2b867ab44b5be340dd9ba5cfe61784e8c9324de3b6422e3bcffa"
MODULE = "sa_cpitr.run_hybrid"


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _PatchedLoopFinder(importlib.abc.MetaPathFinder):
    """Serves supplement_patch/run_hybrid.py for the module name sa_cpitr.run_hybrid."""

    served = 0

    def find_spec(self, fullname, path=None, target=None):
        if fullname != MODULE:
            return None
        _PatchedLoopFinder.served += 1
        return importlib.util.spec_from_file_location(MODULE, PATCHED)


def install(supp_root, verbose=True):
    """Check the files and install the import hook; returns the manifest record."""
    orig = os.path.join(os.path.abspath(supp_root), "src", "sa_cpitr", "run_hybrid.py")
    if sha_file(orig) != ORIGINAL_SHA256:
        raise SystemExit(f"{orig} is not the submitted run_hybrid.py (sha256 differs)")
    if sha_file(PATCHED) != PATCHED_SHA256:
        raise SystemExit(f"{PATCHED} differs from the reviewed patched file (sha256)")
    if MODULE in sys.modules:
        raise SystemExit(f"{MODULE} is already imported; install() must run before the drivers import it")
    if not any(isinstance(f, _PatchedLoopFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _PatchedLoopFinder())
    if verbose:
        print(f"[e1fix] {MODULE} will be loaded from the patched file (sha256 {PATCHED_SHA256[:12]})", flush=True)
    return dict(module=MODULE, patched_file="code/supplement_patch/run_hybrid.py",
                patched_sha256=PATCHED_SHA256, original_sha256=ORIGINAL_SHA256,
                diff_sha256=sha_file(DIFF), e1fix_sha256=sha_file(os.path.abspath(__file__)))


def verify_loaded(supp_root):
    """After the run: the loop module in use is the patched file, and no module object
    was created from the supplement's original file."""
    orig = os.path.realpath(os.path.join(os.path.abspath(supp_root), "src", "sa_cpitr", "run_hybrid.py"))
    mod = sys.modules.get(MODULE)
    loaded = getattr(mod, "__file__", None)
    from_original = sorted(name for name, m in list(sys.modules.items())
                           if getattr(m, "__file__", None) and os.path.realpath(m.__file__) == orig)
    return dict(module_imported=mod is not None,
                module_file_is_patched=bool(loaded) and os.path.realpath(loaded) == os.path.realpath(PATCHED),
                modules_from_original_file=from_original, hook_served=_PatchedLoopFinder.served)

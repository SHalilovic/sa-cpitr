"""Mode A with the correction recomputed for the current surrogate (revision 2).

The theory's Mode A model at an anchor point c_a is
    m_A(c) = J_theta(c) + <g_a - g_theta(c_a), c - c_a>,
with the CURRENT surrogate theta in both terms, so that the model gradient at
c_a is the anchored gradient g_a and the solver bound eta_g^h is the gradient
certificate there.

The supplement (src/sa_cpitr/hybrid_cert.py, HybridCase) computes
delta = g_a - g_theta(c_a) once, at entry, from the gradient the loop passes
in, and keeps it while Mode A is active (it is released after an accepted
step).  Two situations make the model gradient at c_a differ from g_a while
eta_g^h is still reported:
  (a) the loop refines the network after a rejected step while Mode A stays
      active;
  (b) the entry through the value dead zone (run_hybrid.py, after the ratio
      test) passes the gradient certified BEFORE the refinement that follows
      the rejected step, so delta belongs to the previous network already at
      entry.

install(hc) replaces two methods of hc.HybridCase:
  enter_mode_A  also stores g_a and marks the correction as not yet checked
                against any network;
  certify       before applying Mode A, recomputes delta = g_a - g_theta(c_a)
                whenever the parameters of the network it is called with differ
                from those delta was computed for (one surrogate certificate at
                c_a, no PDE solve; corrections already computed for the same
                parameters during this Mode A episode are reused).
The parameters are identified by a SHA-256 fingerprint of the network's
state_dict (names, dtypes, shapes and values), so the check does not depend on
the loop calling net_changed() after every change (the candidate network is
also refined in place without it).  Recomputing for unchanged parameters gives
the same delta bit for bit (the surrogate certificate is a deterministic
function of the parameters and the point), so the fix changes nothing where
delta was already current.  Everything else (events, gates, anchors, acceptance
test, release after an accepted step, net_changed and the probe cache) is
unchanged.

Revision 1 (used by the CPU pilots, kept in ../pilot_cpu/code_used/) keyed the
correction on the network object and HybridCase._net_version and accepted the
entry gradient as current for the version at entry; that misses (b).  The CPU
pilot A_c2w_tol2e-5_s0 entered through the value dead zone and logged
chi + eta_g = 7.89e-5 at the anchor instead of chi(g_a) + eta_g^h = 3.79e-5.
"""
from __future__ import annotations

import hashlib

import numpy as np


def net_fingerprint(net):
    """SHA-256 over the network's state_dict: names, dtypes, shapes, values."""
    h = hashlib.sha256()
    sd = net.state_dict()
    for name in sd:
        t = sd[name]
        a = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
        a = np.ascontiguousarray(a)
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def install(hc, verbose=True, log=None, context=None):
    """Patch hc.HybridCase in place.

    `log` (a list) receives one dict per recomputation; `context` (optional
    callable returning a dict, e.g. the loop iteration) is merged into it.
    """
    H = hc.HybridCase
    if getattr(H, "_modeA_fix_installed", False):
        return
    original_certify = H.certify

    def enter_mode_A(self, c_k, g_a, eta_g_h, g_theta):
        self.mode_A = dict(c_k=np.asarray(c_k, float).copy(),
                           g_a=np.asarray(g_a, float).copy(),
                           delta=np.asarray(g_a, float) - np.asarray(g_theta, float),
                           eta_g_h=float(eta_g_h),
                           # the network that g_theta came from is not known here:
                           # the first certify() after entry recomputes delta
                           delta_for=None,
                           # fingerprint -> delta for the parameters met in this episode
                           # (the loop alternates between the network and the candidate)
                           delta_by_fp={})

    def certify(self, net, c, args):
        mA = self.mode_A
        if mA is not None:
            fp = net_fingerprint(net)
            if mA["delta_for"] != fp and fp in mA["delta_by_fp"]:
                mA["delta"] = mA["delta_by_fp"][fp]
                mA["delta_for"] = fp
            elif mA["delta_for"] != fp:
                g_th = np.asarray(self._case.certify(net, mA["c_k"], args)["g"], float)
                new = mA["g_a"] - g_th
                mA["delta_by_fp"][fp] = new
                shift = float(np.linalg.norm(new - mA["delta"]))
                if log is not None:
                    rec = dict(version=int(self._net_version), first_after_entry=mA["delta_for"] is None,
                               shift=shift, norm_delta=float(np.linalg.norm(new)), net_fp=fp[:12])
                    if context is not None:
                        try:
                            rec.update(context())
                        except Exception:                          # noqa: BLE001
                            pass
                    log.append(rec)
                if verbose and shift > 0.0:
                    print(f"      [modeA-fix] delta recomputed for the current surrogate "
                          f"(net version {self._net_version}): |shift|={shift:.3e}", flush=True)
                mA["delta"] = new
                mA["delta_for"] = fp
        return original_certify(self, net, c, args)

    H.enter_mode_A = enter_mode_A
    H.certify = certify
    H._modeA_fix_installed = True

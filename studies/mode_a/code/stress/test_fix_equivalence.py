#!/usr/bin/env python3
"""Tests of the Mode A fix (no PDE solve, no torch, a few seconds).

Implementations of sa_cpitr.hybrid_cert.HybridCase are compared on a linear
stand-in surrogate g_theta(c) = W c + b (FakeCase) that the test changes in
place, as the trust-region loop does when it refines the network:

  submitted  the supplement's class, unchanged;
  patched    the supplement's class with modeA_fix.install() (used by the runs);
  revised    supplement_patch/hybrid_cert.py (the file for the revised
             supplement);
  rev1       the first revision of the fix, used by the CPU pilots
             (../pilot_cpu/code_used/modeA_fix_pilots.py; check 4 only, skipped
             when the file is absent).

Checks
  1. submitted: after a network change the model gradient at the anchor is
     g_a + (change of the network gradient there) while eta_g^h is reported;
  2. patched and revised: the model gradient at the anchor is g_a after every
     network change, for the main network and for a second network object
     (the candidate network of the loop), and eta_g^h is reported there; away
     from the anchor eta_g + ||delta|| is reported for the current delta;
  3. entry through the value dead zone (the loop certifies, refines after the
     rejected step, calls net_changed() and enters Mode A with the gradient
     certified before the refinement): patched and revised give g_a at the
     anchor at the first certificate after entry; the submitted class gives
     g_a + d;
  4. the same entry with rev1 gives g_a + d (the case rev1 missed);
  5. a network changed in place without net_changed() (the loop refines the
     candidate network this way): patched and revised use the correction of
     the changed parameters;
  6. where the correction is current (no network change while Mode A is
     active) patched, revised and submitted give bitwise identical
     certificates on 200 random sequences;
  7. patched and revised give identical certificates (J, g, eta_g) on 200
     random sequences of 40 operations each (enter Mode A with a current or an
     earlier gradient, change a network with or without net_changed(), switch
     network object, certify at the anchor or elsewhere, leave).

    python test_fix_equivalence.py --supp <supplementary_code>
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class Net:
    def __init__(self, W, b):
        self.W, self.b = np.array(W, float), np.array(b, float)

    def state_dict(self):
        return {"W": self.W, "b": self.b}


class FakeCase:
    p = 3
    bounds = None

    def certify(self, net, c, args):
        c = np.asarray(c, float)
        return dict(J=float(0.5 * c @ net.W @ c + net.b @ c), g=net.W @ c + net.b,
                    eta_J=1e-3, eta_g=1e-2)


class FakeStore:
    sol = None

    def has_usable_anchor(self):
        return False


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load(supp):
    """Three separate module objects (the class of one is never patched by another)."""
    src = os.path.join(os.path.abspath(supp), "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    sys.path.insert(0, HERE)
    original = os.path.join(src, "sa_cpitr", "hybrid_cert.py")
    sub = _load_file("hybrid_cert_submitted", original)
    pat = _load_file("hybrid_cert_patched", original)
    import modeA_fix
    modeA_fix.install(pat, verbose=False)
    rev = _load_file("hybrid_cert_revised", os.path.join(HERE, "supplement_patch", "hybrid_cert.py"))
    r1 = None
    r1_fix = os.path.join(HERE, "..", "pilot_cpu", "code_used", "modeA_fix_pilots.py")
    if os.path.exists(r1_fix):
        r1 = _load_file("hybrid_cert_rev1", original)
        _load_file("modeA_fix_rev1", r1_fix).install(r1, verbose=False)
    return sub, pat, rev, r1


def dead_zone_entry(H):
    """certify, refine + net_changed(), enter with the gradient from before."""
    case = H(FakeCase(), FakeStore(), probe_fn=None, verbose=False)
    net = Net(np.diag([1.0, 2.0, 3.0]), [0.1, -0.2, 0.3])
    c_a, g_a, eta_h = np.array([0.5, -0.5, 1.0]), np.array([0.7, -0.9, 3.4]), 1e-7
    g_before = case.certify(net, c_a, None)["g"]
    d = np.array([2e-3, 1e-3, -1e-3])
    net.b = net.b + d
    case.net_changed()
    case.enter_mode_A(c_a, g_a, eta_h, g_before)
    return case.certify(net, c_a, None), g_a, d, eta_h


def in_place_change(H):
    """a network changed without net_changed(), then certified at the anchor."""
    case = H(FakeCase(), FakeStore(), probe_fn=None, verbose=False)
    net = Net(np.diag([1.0, 2.0, 3.0]), [0.1, -0.2, 0.3])
    c_a, g_a, eta_h = np.array([0.5, -0.5, 1.0]), np.array([0.7, -0.9, 3.4]), 1e-7
    case.enter_mode_A(c_a, g_a, eta_h, case.certify(net, c_a, None)["g"])
    case.certify(net, c_a, None)
    net.b = net.b + np.array([-1e-3, 4e-3, 2e-3])
    return case.certify(net, c_a, None), g_a


def static_sequence(H, rng, n_ops=40):
    """Mode A entered with the current gradient and no network change while active."""
    case = H(FakeCase(), FakeStore(), probe_fn=None, verbose=False)
    net = Net(np.diag(rng.uniform(0.5, 3.0, 3)), rng.normal(size=3))
    out = []
    for _ in range(n_ops):
        op = rng.integers(0, 5)
        if op == 0 and case.mode_A is None:
            c_a = rng.normal(size=3)
            case.enter_mode_A(c_a, rng.normal(size=3), float(rng.uniform(1e-9, 1e-6)),
                              case.certify(net, c_a, None)["g"])
        elif op == 1 and case.mode_A is None:          # refine only outside Mode A
            net.b = net.b + rng.normal(scale=1e-3, size=3)
            case.net_changed()
        elif op == 2 and case.mode_A is not None:
            r = case.certify(net, case.mode_A["c_k"], None)
            out.append((r["J"], *r["g"], r["eta_g"]))
        elif op == 3:
            r = case.certify(net, rng.normal(size=3), None)
            out.append((r["J"], *r["g"], r["eta_g"]))
        elif op == 4 and rng.random() < 0.2:
            case.leave_mode_A()
    return np.array(out, float)


def scenario(H):
    case = H(FakeCase(), FakeStore(), probe_fn=None, verbose=False)
    net = Net(np.diag([1.0, 2.0, 3.0]), [0.1, -0.2, 0.3])
    c_a, g_a, eta_h = np.array([0.5, -0.5, 1.0]), np.array([0.7, -0.9, 3.4]), 1e-7
    case.enter_mode_A(c_a, g_a, eta_h, case.certify(net, c_a, None)["g"])
    d = np.array([1e-3, -2e-3, 5e-4])
    net.b = net.b + d
    case.net_changed()
    after = case.certify(net, c_a, None)
    cand = copy.deepcopy(net)
    cand.b = cand.b + 10 * d
    case.net_changed()
    cc = case.certify(cand, c_a + 0.1, None)
    main_again = case.certify(net, c_a, None)
    return dict(after=after, cand=cc, main_again=main_again, g_a=g_a, d=d, eta_h=eta_h, cand_net=cand, c_a=c_a)


def random_sequence(H, rng, n_ops=40):
    case = H(FakeCase(), FakeStore(), probe_fn=None, verbose=False)
    nets = [Net(np.diag(rng.uniform(0.5, 3.0, 3)), rng.normal(size=3))]
    cur = 0
    out = []
    g_prev = None
    for _ in range(n_ops):
        op = rng.integers(0, 7)
        if op == 0 and case.mode_A is None:
            c_a = rng.normal(size=3)
            g_a = rng.normal(size=3)
            g_now = case._case.certify(nets[cur], c_a, None)["g"]
            # current gradient, or one certified before the last refinement
            g_th = g_prev if (g_prev is not None and rng.random() < 0.5) else g_now
            case.enter_mode_A(c_a, g_a, float(rng.uniform(1e-9, 1e-6)), g_th)
        elif op == 1:                                   # refine the current network
            if case.mode_A is None:
                g_prev = case._case.certify(nets[cur], rng.normal(size=3), None)["g"]
            nets[cur].b = nets[cur].b + rng.normal(scale=1e-3, size=3)
            case.net_changed()
        elif op == 6:                                   # in-place change, no net_changed()
            nets[cur].b = nets[cur].b + rng.normal(scale=1e-3, size=3)
        elif op == 2:                                   # a candidate network appears / is used
            nets.append(copy.deepcopy(nets[cur]))
            nets[-1].b = nets[-1].b + rng.normal(scale=1e-2, size=3)
            case.net_changed()
            cur = len(nets) - 1 if rng.random() < 0.5 else cur
        elif op == 3 and case.mode_A is not None:       # certify at the anchor
            r = case.certify(nets[cur], case.mode_A["c_k"], None)
            out.append((r["J"], *r["g"], r["eta_g"]))
        elif op == 4:                                   # certify elsewhere
            r = case.certify(nets[cur], rng.normal(size=3), None)
            out.append((r["J"], *r["g"], r["eta_g"]))
        elif op == 5 and rng.random() < 0.2:
            case.leave_mode_A()
    return np.array(out, float)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--supp", default=os.environ.get("SACPITR_SUPP"))
    A = ap.parse_args(argv)
    sub, pat, rev, r1 = load(A.supp)
    assert pat.HybridCase is not sub.HybridCase and not getattr(sub.HybridCase, "_modeA_fix_installed", False)
    fixed = (("patched", pat.HybridCase), ("revised", rev.HybridCase))

    # 1. submitted code: outdated correction
    s = scenario(sub.HybridCase)
    assert np.allclose(s["after"]["g"], s["g_a"] + s["d"], atol=1e-15) and s["after"]["eta_g"] == s["eta_h"]
    print("1. submitted: after a network change the model gradient at the anchor is g_a + d "
          f"(|d| = {np.linalg.norm(s['d']):.2e}) with eta_g^h = {s['eta_h']:.0e} reported")
    # 2. patched and revised
    for name, H in fixed:
        s = scenario(H)
        assert np.allclose(s["after"]["g"], s["g_a"], atol=1e-15) and s["after"]["eta_g"] == s["eta_h"], name
        assert np.allclose(s["main_again"]["g"], s["g_a"], atol=1e-15), name
        net_c, c_a = s["cand_net"], s["c_a"]
        expect = (net_c.W @ (c_a + 0.1) + net_c.b) + (s["g_a"] - (net_c.W @ c_a + net_c.b))
        assert np.allclose(s["cand"]["g"], expect, atol=1e-15), name
        delta = s["g_a"] - (net_c.W @ c_a + net_c.b)
        assert abs(s["cand"]["eta_g"] - (1e-2 + np.linalg.norm(delta))) < 1e-15, name
        print(f"2. {name}: model gradient at the anchor = g_a after every network change; "
              "candidate network uses its own correction; eta_g + ||delta|| away from the anchor")
    # 3. entry through the value dead zone
    r, g_a, d, eta_h = dead_zone_entry(sub.HybridCase)
    assert np.allclose(r["g"], g_a + d, atol=1e-15)
    for name, H in fixed:
        r, g_a, d, eta_h = dead_zone_entry(H)
        assert np.allclose(r["g"], g_a, atol=1e-15) and r["eta_g"] == eta_h, name
    print("3. value-dead-zone entry (gradient from before the refinement): patched and revised give g_a at the "
          "anchor at the first certificate; submitted gives g_a + d")
    # 4. the first revision of the fix misses this entry
    if r1 is not None:
        r, g_a, d, eta_h = dead_zone_entry(r1.HybridCase)
        assert np.allclose(r["g"], g_a + d, atol=1e-15)
        print(f"4. rev1 (CPU pilots): value-dead-zone entry gives g_a + d (|d| = {np.linalg.norm(d):.2e}); "
              "revision 2 recomputes at the first certificate after entry")
    else:
        print("4. skipped (rev1 not present)")
    # 5. in-place change without net_changed()
    for name, H in fixed:
        r, g_a = in_place_change(H)
        assert np.allclose(r["g"], g_a, atol=1e-15), name
    print("5. patched and revised: network changed in place without net_changed() -> g_a at the anchor")
    # 6. no change where the correction is current
    n_vals = 0
    for seed in range(200):
        a0 = static_sequence(sub.HybridCase, np.random.default_rng(seed))
        for name, H in fixed:
            a1 = static_sequence(H, np.random.default_rng(seed))
            assert a0.shape == a1.shape and np.array_equal(a0, a1), f"{name} sequence {seed} differs from submitted"
        n_vals += a0.size
    print(f"6. correction current: patched, revised and submitted bitwise identical on 200 sequences "
          f"({n_vals} certificate values each)")
    # 7. equivalence of the two fixed implementations
    n_vals = 0
    for seed in range(200):
        a = random_sequence(pat.HybridCase, np.random.default_rng(seed))
        b = random_sequence(rev.HybridCase, np.random.default_rng(seed))
        assert a.shape == b.shape and np.array_equal(a, b), f"sequence {seed} differs"
        n_vals += a.size
    print(f"7. patched and revised identical on 200 random sequences ({n_vals} certificate values compared bitwise)")
    print("OK")


if __name__ == "__main__":
    main()

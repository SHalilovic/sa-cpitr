"""SA-CPITR: the solver-assisted certified trust-region loop.

`run_sa_cpitr(case, args)` runs the surrogate-only certified trust-region
iteration of `cpitr_core` (CPITR) with an event-triggered solve layer
inserted; `hybrid_parser` adds the flags of that layer to the base parser.
Every insertion is marked `# [SA]`; everything else is the surrogate-only
algorithm from `cpitr_core`, so `--solve_budget 0` reproduces CPITR.  The
loop is driven by src/run_campaign.py and src/run_ood.py, e.g.

    python src/run_campaign.py --solve_budget 5

Solve events (--triggers) and the roles they call (--roles):

  E2 noise-dominated rejection streak -> R1 state anchor (recentering);
                                         the paper's objective event E_J
  E1 lost race, E3 stalled collapse   -> R2 gradient anchor ("mode A": the
                                         reference solver's reduced gradient
                                         replaces the surrogate's; E3 also
                                         restarts the radius)
  E4 terminal shortfall               -> R3 anchored terminal test
  E1, E3 and E4 together form the paper's gradient event E_g.

All events are computable diagnostics of the surrogate's certificates, never
of the truth.  The solve budget (--solve_budget), the gain discipline
(--gain_theta: a solve must improve the certificate it targets by the factor
theta, else the role is disabled at that control and the reference-solver
mesh is refined) and the finite mesh ladder keep the number of solves
bounded.

Options that select the rules:
  --gate_constants  'theory' (default): kappa_g = beta(1-eta2)/16,
                    kappa_J = (1-eta2)/8, the constants of the acceptance
                    lemma; 'relaxed': (1-eta2)/4 for both.
  --abstain_policy  'budget_first' (default; budget-before-abstention): the
                    abstention rules (eta_g plateau, futility, value dead
                    zone) may stop a run only after the gradient anchor the
                    budget allows has been offered (R3 inside tolerance, R2
                    outside); 'legacy': the order used in the main campaign
                    and the ablation, where a run can stop with budget left.
  --ej_policy       'demand' (default; demand-aware state anchor): E2 fires
                    only if a state anchor with expected gain g
                    (--r1_gain_expect) could flip the width-dominated
                    rejection, g*(eta_J(c_k) + eta_J(c_k+s)) <=
                    (rho_raw - eta1)*pred.  Otherwise the rejection is
                    pred-limited (the chi^2 demand wall); after
                    --dead_zone_patience of them the run offers the gradient
                    anchor and then stops as 'value_dead_zone' with its best
                    certified iterate.  'legacy': E2 fires on the streak
                    alone, as in the main campaign and the ablation.
  --e1_guard        'race' (default): E1 fires on the dimensionless deficit
                    race (the race test); 'legacy' also requires Delta < chi.
  --r3_when         'shortfall' (default): R3 fires once the terminal
                    shortfall has persisted --r3_patience refine iterations;
                    'plateau': only after the eta_g plateau test.
  --frozen_surrogate, --offline_scale   ablation baselines (see their help).

Outputs in --outdir: log.csv (one row per iteration, including the solve
layer columns, the observable curvatures kappa_C, kappa_s and the state
anchor demand columns), summary.json (with the running maxima kappa_hat,
the solve ledger and the budget-first events), model_best.pt, model_final.pt
and the plots of `cpitr_core`.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import os
import time

import numpy as np
import torch

from cpitr_core import (_plot, _row, apply_smoke, base_parser, certify_gap,
                        classify_rejection, criticality, effective_delta_min,
                        gate_scale, have_ipopt, refine_at,
                        resolve_inner_method, should_terminal_refine,
                        solve_subproblem, solver_ladder, train_offline)

from .hybrid_cert import (AnchorStore, HybridCase, case_key_of,
                          check_gradient_consistency, solver_kwargs_from_args)
from .ledger import GainDiscipline, NoiseMonitor, RaceMonitor, SolveLedger
from .probes import get_probe, reg_mask_for

SA_ROW_KEYS = dict(sa_mode="tr", sa_solves=0, sa_anchored=0, sa_event="",
                   eta_J_cand=float("nan"), sum_etaJ=float("nan"),
                   e2_feasible=-1, e2_suppressed=0)


def _row_sa(*a, sa_mode="tr", sa_solves=0, sa_anchored=0, sa_event="",
            kappa_C=float("nan"), kappa_s=float("nan"),
            eta_J_cand=float("nan"), sum_etaJ=float("nan"), e2_feasible=-1,
            e2_suppressed=0, **kw):
    """`_row` plus the solve-layer columns (sa_*), the observable curvatures
    (kappa_C, kappa_s) and the state-anchor demand columns (eta_J_cand,
    sum_etaJ, e2_feasible, e2_suppressed), present on EVERY row."""
    r = _row(*a, **kw)
    r.update(sa_mode=str(sa_mode), sa_solves=int(sa_solves),
             sa_anchored=int(bool(sa_anchored)), sa_event=str(sa_event),
             kappa_C=float(kappa_C), kappa_s=float(kappa_s),
             eta_J_cand=float(eta_J_cand), sum_etaJ=float(sum_etaJ),
             e2_feasible=int(e2_feasible), e2_suppressed=int(e2_suppressed))
    return r


def hybrid_parser(prog: str, outdir: str):
    """`cpitr_core.base_parser` plus the SA-CPITR flags."""
    pr = base_parser(prog, outdir)
    g = pr.add_argument_group("solver-assisted layer")
    g.add_argument("--solve_budget", type=int, default=5,
                   help="max anchor-creating solve events per run (0 = "
                        "surrogate-only CPITR)")
    g.add_argument("--roles", type=str, default="R1,R2,R3",
                   help="enabled solve roles, comma separated")
    g.add_argument("--triggers", type=str, default="E1,E2,E3,E4",
                   help="enabled events, comma separated")
    g.add_argument("--gain_theta", type=float, default=0.5,
                   help="required improvement factor per committed solve")
    g.add_argument("--race_patience", type=int, default=2,
                   help="consecutive deficit rises inside the stalled regime")
    g.add_argument("--noise_streak", type=int, default=2,
                   help="consecutive noise-dominated rejections before R1")
    g.add_argument("--r3_when", choices=("shortfall", "plateau"),
                   default="shortfall",
                   help="'shortfall' (default): fire R3 as soon as the "
                        "terminal shortfall regime has persisted "
                        "--r3_patience refine iterations; 'plateau': fire it "
                        "only after the eta_g plateau test")
    g.add_argument("--r3_patience", type=int, default=1,
                   help="refine iterations inside the shortfall regime before "
                        "R3 fires (with --r3_when shortfall)")
    g.add_argument("--sa_consistency", choices=("disable", "warn", "abort",
                                                "off"), default="disable",
                   help="what to do if ||g_theta - g_a|| exceeds the sum of "
                        "the two certificates (which is impossible unless the "
                        "reference solver models a different problem): "
                        "disable = drop all anchors and continue solver-free")
    g.add_argument("--anchor_level", type=int, default=0,
                   help="starting rung of the reference-solver mesh ladder")
    g.add_argument("--gate_constants", choices=("theory", "relaxed"),
                   default="theory",
                   help="'theory': kappa_g = beta(1-eta2)/16, "
                        "kappa_J = (1-eta2)/8, the constants the "
                        "acceptance lemma is proved under; 'relaxed': "
                        "(1-eta2)/4 for both (looser; the lemma is not "
                        "proved under it)")
    g.add_argument("--cauchy_beta", type=float, default=1.0,
                   help="Cauchy-decrease fraction beta used in kappa_g")
    # --- defaults overridden so that the run matches the theory exactly -----
    # gate_scale_mode: the floored gate of the convergence theorem is
    #   max(kappa_g*min(chi,Delta), kappa_g*tol);  the base parser's 'auto'
    #   multiplies the floor by a certified curvature scale S in [1e-2,1e2],
    #   which is not part of the theory and alters the tol-criticality
    #   conclusion to (1+kappa_g)*tol*S.  'abs' sets S = 1.
    # gap_cap_delta: capping Delta by the certified distance to the optimizer
    #   is an external shrink of the radius, and the radius-floor step of the
    #   convergence proof assumes Delta only ever shrinks by gamma_s from above
    #   the threshold.  Off by default; still available as a heuristic.
    pr.set_defaults(gate_scale_mode="abs", gap_cap_delta=False)
    g.add_argument("--sa_verbose", action="store_true", default=True)
    # --- E1 guard and ablation baselines ------------------------------------
    g.add_argument("--e1_guard", choices=("race", "legacy"), default="race",
                   help="E1 regime guard: 'race' (default) fires on the "
                        "dimensionless deficit race alone (the race test: "
                        "d_k > 1 rising for --race_patience iterations with "
                        "the gate still violated after the refinement budget "
                        "and the last step rejected); 'legacy' additionally "
                        "requires Delta < chi, which compares a control-space "
                        "radius with a gradient-scale criticality")
    g.add_argument("--offline_scale", type=float, default=1.0,
                   help="ablation: multiply offline_epochs AND refine_epochs "
                        "by this factor (0.25 = a quarter of the training "
                        "budget everywhere), applied after all other flags")
    g.add_argument("--frozen_surrogate", action="store_true", default=False,
                   help="ablation baseline (the practice competitor): train "
                        "the PINN offline, FREEZE it, and minimize its "
                        "objective over the feasible set with a plain "
                        "gradient-based NLP -- NO trust region (one "
                        "radius-free subproblem; the macro-solve is repeated "
                        "from the landed point up to --frozen_iters times "
                        "only so the inner optimizer can converge on its "
                        "own optimum).  No refinement, no solves, no gates; "
                        "certificates are evaluated and LOGGED at every "
                        "visited point but never influence a decision; the "
                        "result is returned uncertified")
    g.add_argument("--frozen_iters", type=int, default=3,
                   help="frozen baseline: max radius-free macro-solves "
                        "(re-solve from the landed point until chi_theta <= "
                        "tol or the point stops moving; 1 = the literal "
                        "single solve)")
    # --- event-layer rules: budget-before-abstention, demand-aware E2 -------
    g.add_argument("--abstain_policy", choices=("budget_first", "legacy"),
                   default="budget_first",
                   help="budget_first (default): the eta_g plateau, "
                        "futility and value-dead-zone rules may stop the run "
                        "only after the gradient anchor the budget allows "
                        "has been offered (R3 inside tolerance, R2 / mode A "
                        "outside); legacy: the order of the main campaign and "
                        "the ablation (these rules may stop the run with "
                        "budget left)")
    g.add_argument("--ej_policy", choices=("demand", "legacy"),
                   default="demand",
                   help="demand (default): E2 fires only if a state anchor "
                        "with expected gain --r1_gain_expect could flip the "
                        "width-dominated rejection; legacy: E2 fires on the "
                        "noise streak alone (the rule of the main campaign "
                        "and the ablation)")
    g.add_argument("--r1_gain_expect", type=float, default=0.05,
                   help="expected factor by which a state anchor reduces "
                        "eta_J at both endpoints (observed in the "
                        "ablation: 0.01-0.05)")
    g.add_argument("--dead_zone_patience", type=int, default=3,
                   help="consecutive pred-limited width rejections before "
                        "the run offers the gradient anchor and, failing "
                        "that, stops as 'value_dead_zone'")
    g.add_argument("--frozen_delta", type=float, default=1e6,
                   help="frozen baseline: radius passed to the subproblem "
                        "(large = inactive ball constraint = no trust "
                        "region)")
    return pr


def run_sa_cpitr(case, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    print(f"[cfg] case={case.name} p={case.p} device={device} "
          f"outdir={args.outdir}", flush=True)

    # ---- ablation options -------------------------------------------------
    scale = float(getattr(args, "offline_scale", 1.0))
    if scale != 1.0:
        args.offline_epochs = max(1, int(round(args.offline_epochs * scale)))
        args.refine_epochs = max(1, int(round(args.refine_epochs * scale)))
        print(f"[cfg] offline_scale={scale:g}: offline_epochs="
              f"{args.offline_epochs}, refine_epochs={args.refine_epochs}",
              flush=True)
    frozen = bool(getattr(args, "frozen_surrogate", False))
    if frozen:
        # offline-PINN baseline: what a practitioner gets who trains once and
        # trusts the surrogate.  The trust-region machinery is bypassed
        # entirely (see the frozen block before the main loop); the
        # certificates are computed for the LOG only.
        args.solve_budget = 0
        args.probe_rounds = 0
        args.triggers = ""
        print("[cfg] FROZEN-SURROGATE baseline: gradient-based optimization "
              "of the frozen surrogate over the feasible set -- no trust "
              "region, no refinement, no solves, no gates; certificates "
              "logged only.", flush=True)

    eta1, eta2 = args.eta1, args.eta2
    gsh, gex = args.gamma_shrink, args.gamma_expand
    # ---- gate constants -------------------------------------------------- [SA]
    # The acceptance-at-small-radius lemma is proved under
    #     kappa_g <= beta(1-eta2)/16 ,   kappa_J <= (1-eta2)/8 ,
    # because the certified numerator can differ from the true decrease by
    # TWICE the sum of the objective majorants, which contributes 4*kappa_J to
    # |rho_hat - 1|.  With the relaxed value (1-eta2)/4 for both and
    # eta2 = 0.75, that term alone equals 1-eta2 and leaves no room for the
    # discrepancy term, so the lemma -- and with it global convergence and the
    # solve-complexity bound -- is not proved under --gate_constants relaxed.
    # The theory values only tighten the gates; a certificate is valid under
    # either setting, but only the theory values satisfy the hypotheses of
    # the theorems.
    if getattr(args, "gate_constants", "theory") == "relaxed":
        kg = kJ = (1 - eta2) / 4.0
    else:
        kg = args.cauchy_beta * (1 - eta2) / 16.0
        kJ = (1 - eta2) / 8.0

    # ---------------------------------------------------------------- [SA]
    roles = {r.strip() for r in args.roles.split(",") if r.strip()}
    trig = {t.strip() for t in args.triggers.split(",") if t.strip()}
    ledger = SolveLedger(budget=int(args.solve_budget))
    gain = GainDiscipline(theta=float(args.gain_theta))
    race = RaceMonitor(patience=int(args.race_patience))
    noise_mon = NoiseMonitor(streak=int(args.noise_streak))
    ckey = case_key_of(case.name)
    skw = solver_kwargs_from_args(ckey, args)
    store = AnchorStore(ckey, ledger, gain, level=int(args.anchor_level),
                        verbose=bool(args.sa_verbose), case_kwargs=skw)
    if store.sol.p != case.p:
        raise SystemExit(
            f"[fatal] control dimension mismatch: surrogate case has p="
            f"{case.p} but the reference solver has p={store.sol.p}.  The "
            f"reference solvers are written for the published dimensions "
            f"(case3 p=4, case4 p=12, case5 p=16, case6 p=10); "
            f"re-run without overriding --p/--n_act, or extend solvers/cases.py.")
    base_case = case
    case = HybridCase(case, store, get_probe(ckey),
                      reg_mask=reg_mask_for(ckey, base_case.p),
                      verbose=bool(args.sa_verbose))
    print(f"[SA] budget={ledger.budget} roles={sorted(roles)} "
          f"triggers={sorted(trig)} theta={gain.theta} "
          f"solver={store.sol.name} level={store.level} "
          f"constants={skw or 'defaults'}", flush=True)
    r1_pending = False           # E2 asks for a recentering solve next iterate
    mode_A_iters, r3_attempts = [], []
    consistency = dict(checked=False, ok=None, gap=None, allowed=None,
                       action="none")

    def anchor_consistent(cert, g_a, eta_g_h, k):
        """Guard: both certificates bound the SAME reduced gradient, so
        ||g_theta - g_a|| <= eta_g + eta_g^h.  A violation means the reference
        solver is modelling a different problem (e.g. a different
        regularization weight alpha); it is checked once, at the first
        gradient anchor."""
        if args.sa_consistency == "off" or consistency["checked"]:
            return True
        ok, gap, allowed = check_gradient_consistency(
            cert["g"], cert["eta_g"], g_a, eta_g_h)
        consistency.update(checked=True, ok=bool(ok), gap=float(gap),
                           allowed=float(allowed))
        if ok:
            print(f"      [SA] consistency OK at k={k}: "
                  f"||g_theta-g_a||={gap:.3e} <= eta_g+eta_g^h={allowed:.3e}",
                  flush=True)
            return True
        msg = (f"[SA] CONSISTENCY VIOLATION at k={k}: "
               f"||g_theta - g_a|| = {gap:.3e} exceeds eta_g + eta_g^h = "
               f"{allowed:.3e}.  The reference solver and the surrogate are "
               f"NOT solving the same reduced problem (check --alpha, the PDE "
               f"constants and the target).")
        if args.sa_consistency == "abort":
            consistency["action"] = "abort"
            raise SystemExit(msg)
        if args.sa_consistency == "disable":
            consistency["action"] = "disable"
            for a_ in store.anchors:
                a_.valid = False
            case.anchors_disabled = True
            print(msg + "  Anchors DISABLED; continuing solver-free.",
                  flush=True)
            return False
        consistency["action"] = "warn"
        print(msg + "  (continuing anyway: --sa_consistency warn)", flush=True)
        return True
    # ---------------------------------------------------------------------

    net = case.build_net(args, device)
    n_par = sum(q.numel() for q in net.parameters())
    print(f"[net] width={args.width} depth={args.depth} "
          f"trainable parameters={n_par:,}", flush=True)
    t0 = time.time()
    print("[offline] training parametric PINN ...", flush=True)
    t_off = time.time()
    train_offline(case, net, args, device)
    t_off = time.time() - t_off

    if hasattr(base_case, "select_start"):
        c_k = np.asarray(case.select_start(net, args, device), dtype=float)
    else:
        c_k = np.array(case.c0, dtype=float)
    Delta = args.delta0
    rows, status = [], "max_iters"
    certified_run = True
    stall_iters = []
    best = dict(bound=float("inf"), k=-1, point=None)
    streak, prev_eta_g, prev_deficit = 0, None, None
    last_accepted = False
    curv_max = None
    kappa_C_max, kappa_s_max = 0.0, 0.0          # running maxima = kappa_hat
    pred_zero_iters, fallback_iters = [], []
    in_terminal_refine = False
    tr_eta_hist, terminal_refine_iters = [], []
    noise_retries, noise_reject_iters = 0, []
    mode = "tr"
    # ---- abstention and demand-aware state-anchor bookkeeping ----------
    e2_suppressed_iters, dead_zone_streak = [], 0
    budget_first_events = []       # (k, reason, role, outcome)
    bf_r3_tried = {}               # control -> number of budget-first R3 tries
    abstained_with_budget = None   # remaining budget at an abstention
    print(f"[nlp] inner solver: requested={args.inner_method} -> "
          f"ladder={solver_ladder(args)}"
          f"{'' if have_ipopt() else '  (cyipopt not installed)'}", flush=True)

    # ---- FROZEN-SURROGATE baseline -- bypass the trust region ------------
    # One radius-free subproblem = one TR macro-iteration with an unlimited
    # radius: the inner NLP minimizes the frozen J_theta over the feasible
    # set from c_k.  Re-solved from the landed point up to --frozen_iters
    # times, purely so the inner optimizer can converge on its own optimum
    # (--frozen_iters 1 is the literal single solve).  Certificates and
    # chi_theta are evaluated and LOGGED at every visited point; nothing is
    # gated, refined or anchored, and the result is returned UNCERTIFIED.
    if frozen:
        DeltaInf = float(args.frozen_delta)
        for j in range(max(1, int(args.frozen_iters))):
            it_t = time.time()
            case.register(c_k)
            c = case.certify(net, c_k, args)
            chi = criticality(case, c_k, c["g"], DeltaInf, args)
            S, S_src = gate_scale(c, args, None)
            if chi <= args.tol:
                break
            c_cand, pred, info = solve_subproblem(case, net, c_k, DeltaInf,
                                                  args, device, k=j)
            step = float(np.linalg.norm(np.asarray(c_cand)
                                        - np.asarray(c_k)))
            rows.append(_row_sa(j, c_k, DeltaInf, c, chi, float("nan"), 1,
                                pred, 0, False, float("nan"), it_t, case,
                                S=S, info=info, sa_mode="frozen",
                                sa_solves=0, sa_anchored=False, sa_event=""))
            print(f"[frozen j={j}] chi_theta={chi:.3e} eta_g={c['eta_g']:.3e}"
                  f" -> radius-free solve: step={step:.3e} pred={pred:.3e}"
                  f" ({time.time()-it_t:.1f}s)", flush=True)
            moved = step > 1e-12 * max(1.0, float(np.linalg.norm(c_k)))
            c_k = np.asarray(c_cand, float)
            if not moved:
                break
        # final visited point (logged with its certificates)
        it_t = time.time()
        case.register(c_k)
        c = case.certify(net, c_k, args)
        chi = criticality(case, c_k, c["g"], DeltaInf, args)
        S, S_src = gate_scale(c, args, None)
        rows.append(_row_sa(len(rows), c_k, DeltaInf, c, chi, float("nan"),
                            1, 0.0, 0, False, float("nan"), it_t, case, S=S,
                            sa_mode="frozen", sa_solves=0, sa_anchored=False,
                            sa_event=""))
        Delta = DeltaInf
        status = "frozen_surrogate_stop_uncertified"
        certified_run = False
        print(f"[frozen] STOP (uncertified): chi_theta={chi:.3e}, "
              f"logged certificate chi+eta_g={chi + c['eta_g']:.3e}"
              f"{' <= tol -- but nothing gated it' if chi + c['eta_g'] <= args.tol else ''}",
              flush=True)

    def budget_first(reason, k, c, chi, Delta, S, chi_small):
        """Budget-before-abstention: before an abstention rule may stop the
        run, offer the gradient anchor the budget still allows (R3 inside
        tolerance, R2 / mode A outside).  When a solve was spent, returns a
        dict with 'certified' (the anchored terminal test passed), 'role'
        and the anchored quantities; a non-certified result means the anchor
        changed the state and the run continues.  Returns None when nothing
        could be offered (no budget, role disabled, anchors disabled, mode A
        already active for R2)."""
        if getattr(args, "abstain_policy", "budget_first") != "budget_first":
            return None
        if not ledger.can_spend() or case.anchors_disabled:
            return None
        if chi_small or in_terminal_refine:
            # inside tolerance: the anchored terminal test (R3), once per
            # control (gain discipline) -- exactly the E4 path
            if "R3" not in roles or gain.is_disabled("R3", c_k):
                return None
            key = tuple(round(float(v), 12) for v in c_k)
            # a gradient anchor at this control and level already exists
            # (E4 or an earlier budget-first attempt): do not re-solve it
            have_here = any(a_.tangents is not None
                            and np.allclose(np.asarray(a_.c_a, float),
                                            np.asarray(c_k, float))
                            for a_ in store.anchors)
            if bf_r3_tried.get(key, 0) > 0 or have_here:
                # a second attempt at the same control must climb the mesh
                # ladder (as the E4 path does; escalating drops the old
                # anchors); when the ladder is exhausted the role is disabled
                if not store.escalate():
                    gain.disabled.add(gain._key("R3", c_k))
                    return None
            bf_r3_tried[key] = bf_r3_tried.get(key, 0) + 1
            a = store.add(c_k, "R3", k, note=f"budget-first ({reason})")
            got = store.anchored_gradient(c_k) if a else None
            if got is None or not anchor_consistent(c, *got[:2], k):
                return None
            g_a, eg_h, _ = got
            chi_a = criticality(case, c_k, g_a, Delta, args)
            bound_a = chi_a + eg_h
            gain.check("R3", c_k, eg_h)
            r3_attempts.append(dict(k=int(k), level=int(store.level),
                                    chi_a=float(chi_a), eta_g_h=float(eg_h),
                                    bound=float(bound_a), reason=reason))
            ok = bool(bound_a <= args.tol)
            budget_first_events.append(dict(k=int(k), reason=reason, role="R3",
                                            outcome="certified" if ok else "continue",
                                            bound=float(bound_a),
                                            level=int(store.level)))
            print(f"      [SA] budget-first ({reason}): R3 anchored terminal "
                  f"test chi_a={chi_a:.3e} + eta_g^h={eg_h:.3e} = {bound_a:.3e}"
                  f" vs tol={args.tol:.1e}", flush=True)
            return dict(certified=ok, bound=bound_a, g_a=g_a, eg_h=eg_h,
                        chi_a=chi_a, role="R3")
        # outside tolerance: mode A (R2)
        if ("R2" not in roles or case.mode_A is not None
                or gain.is_disabled("R2", c_k)):
            return None
        a = store.add(c_k, "R2", k, note=f"budget-first ({reason})")
        got = store.anchored_gradient(c_k) if a else None
        if got is None or not anchor_consistent(c, *got[:2], k):
            return None
        g_a, eg_h, _ = got
        gain.check("R2", c_k, eg_h)
        case.enter_mode_A(c_k, g_a, eg_h, c["g"])
        mode_A_iters.append(k)
        race.reset()
        budget_first_events.append(dict(k=int(k), reason=reason, role="R2",
                                        outcome="mode_A", eta_g_h=float(eg_h)))
        print(f"      [SA] budget-first ({reason}): R2 -> MODE A, eta_g "
              f"{c['eta_g']:.3e} -> {eg_h:.3e}", flush=True)
        return dict(certified=False, g_a=g_a, eg_h=eg_h, role="R2")

    def entry_test(k, c, chi, Delta, S, rounds, stall, it_t, mode, sa_event):
        """Anchored terminal test at a Mode A entry (Algorithm 2, GradientAnchor),
        called right after the centre is recertified with the new gradient
        anchor: the bound enters the best-iterate record, and the centre is
        certified when the bound is <= tol (the caller then stops the run)."""
        bound_a = chi + c["eta_g"]
        if bound_a < best["bound"]:
            best.update(bound=bound_a, k=k, point=list(map(float, c_k)),
                        chi=chi, eta_g=c["eta_g"])
            torch.save(net.state_dict(),
                       os.path.join(args.outdir, "model_best.pt"))
        if bound_a > args.tol:
            return False
        rows.append(_row_sa(k, c_k, Delta, c, chi, float("nan"), 1, 0.0,
                            rounds, stall, float("nan"), it_t, case, S=S,
                            sa_mode=mode, sa_solves=ledger.spent,
                            sa_anchored=c.get("anchored", False),
                            sa_event=sa_event))
        print(f"[k={k}] CERTIFIED STOP at the anchor: chi+eta_g={bound_a:.3e}"
              f"{'  (anchored gradient)' if case.mode_A else ''}", flush=True)
        return True

    for k in range(0 if frozen else args.max_iters):
        it_t = time.time()
        sa_event = ""
        e2_feasible, e2_suppressed_k = -1, 0
        eta_J_cand_k, sum_etaJ_k = float("nan"), float("nan")
        # ---- [SA] E2: a recentering solve was requested last iteration ----
        # The gain discipline requires the recentering solve to improve the
        # certificate it targets by the factor theta, else R1 is disabled at
        # that centre and the mesh is refined before any further R1.  R1
        # carries no tangent information, so the quantity it targets is the
        # OBJECTIVE certificate eta_J (monotone in mu_S); it is recorded before
        # and after the solve, which enforces the discipline already on the
        # first R1 at a control -- the geometric decay that the
        # solve-complexity bound counts on.
        if (r1_pending and "R1" in roles and ledger.can_spend()
                and not case.anchors_disabled
                and not gain.is_disabled("R1", c_k)):
            case.register(c_k)
            c_pre = case.certify(net, c_k, args)
            gain.check("R1", c_k, float(c_pre["eta_J"]))          # seed
            store.add(c_k, "R1", k, note="E2 noise streak")
            c_post = case.certify(net, c_k, args)
            if not gain.check("R1", c_k, float(c_post["eta_J"])):
                print(f"      [SA] R1 gain discipline FAILED at k={k}: eta_J "
                      f"{c_pre['eta_J']:.3e} -> {c_post['eta_J']:.3e} "
                      f"(needed <= {gain.theta:g}x).  R1 disabled at this "
                      f"control;" + (" refining the solver mesh."
                                     if store.can_escalate() else
                                     " mesh ladder exhausted."), flush=True)
                store.escalate()
            else:
                print(f"      [SA] R1 sharpened eta_J {c_pre['eta_J']:.3e} -> "
                      f"{c_post['eta_J']:.3e}", flush=True)
            sa_event = "R1"
            r1_pending = False

        case.register(c_k)                                        # [SA]
        c = case.certify(net, c_k, args)
        chi = criticality(case, c_k, c["g"], Delta, args)
        S, S_src = gate_scale(c, args, curv_max)

        def gate_thr(chi_, D_, S_):
            return max(kg * min(max(chi_, 1e-16), D_), kg * args.tol * S_)

        rounds, stall = 0, False
        while (c["eta_g"] > gate_thr(chi, Delta, S)
               and rounds < args.max_refine_rounds):
            # ---- [SA] in mode A the certificate is the SOLVER's: refining
            # the network cannot move it.  Escalate the mesh instead
            # (finitely many refinements suffice at a noncritical iterate).
            if case.mode_A is not None:
                if ("R2" in roles and ledger.can_spend() and store.escalate()):
                    a = store.add(c_k, "R2", k, note="mode-A gate escalation")
                    got = store.anchored_gradient(c_k) if a else None
                    if got is not None:
                        g_a, eg_h, _ = got
                        case.leave_mode_A()
                        c_pinn = case.certify(net, c_k, args)
                        case.enter_mode_A(c_k, g_a, eg_h, c_pinn["g"])
                        sa_event = "R2-escalate"
                    else:
                        break
                else:
                    break
            else:
                refine_at(case, net, c_k, args, device)
                case.net_changed()                                # [SA]
            c = case.certify(net, c_k, args)
            chi = criticality(case, c_k, c["g"], Delta, args)
            S, S_src = gate_scale(c, args, curv_max)
            rounds += 1
            if args.verbose_gates:
                thr_r = gate_thr(chi, Delta, S)
                print(f"      [k={k}] grad-gate round {rounds}/"
                      f"{args.max_refine_rounds}: eta_g={c['eta_g']:.3e} "
                      f"target={thr_r:.3e} "
                      f"deficit={c['eta_g']/max(thr_r,1e-300):.1f} S={S:.3e}"
                      f"  ({time.time()-it_t:.0f}s)", flush=True)

        if (args.sched_extra_rounds > 0 and rounds < args.max_refine_rounds
                and case.mode_A is None
                and c["eta_g"] <= gate_thr(chi, Delta, S)
                and c["eta_g"] >= args.sched_ratio * max(chi, 1e-16)):
            for _ in range(min(args.sched_extra_rounds,
                               args.max_refine_rounds - rounds)):
                refine_at(case, net, c_k, args, device)
                case.net_changed()                                # [SA]
                c = case.certify(net, c_k, args)
                chi = criticality(case, c_k, c["g"], Delta, args)
                S, S_src = gate_scale(c, args, curv_max)
                rounds += 1
                if c["eta_g"] < args.sched_ratio * chi:
                    break

        if c["eta_g"] > gate_thr(chi, Delta, S):
            stall = True

        # ---------------- online optimality gap ----------------------------
        gap_k = None
        if (args.gap_target > 0 or args.gap_cap_delta) \
                and c.get("H_theta") is not None \
                and c.get("hessian_constant", True):
            gap_k = certify_gap(c, args, chi, case=case, c=c_k)
            if gap_k is not None and gap_k.get("gap_certified"):
                d_k = gap_k["dist_to_optimizer"]
                if args.gap_cap_delta and d_k < Delta:
                    Delta = max(d_k, 10 * args.delta_min)
                if 0 < args.gap_target and d_k <= args.gap_target:
                    status = "gap_target_reached"
                    best = dict(k=k, point=c_k.copy(), bound=chi + c["eta_g"])
                    print(f"[k={k}] GAP TARGET REACHED: certified "
                          f"||c-c*|| <= {d_k:.4e}", flush=True)
                    rows.append(_row_sa(k, c_k, Delta, c, chi, 0.0, 1, 0.0,
                                        rounds, stall, float("nan"), it_t,
                                        case, S=S, sa_mode=mode,
                                        sa_solves=ledger.spent,
                                        sa_anchored=c.get("anchored", False),
                                        sa_event=sa_event))
                    break

        bound_k = chi + c["eta_g"]
        if bound_k < best["bound"]:
            best.update(bound=bound_k, k=k, point=list(map(float, c_k)),
                        chi=chi, eta_g=c["eta_g"])
            torch.save(net.state_dict(),
                       os.path.join(args.outdir, "model_best.pt"))

        if bound_k <= args.tol:
            status = ("certified_critical_anchored" if case.mode_A is not None
                      else "certified_critical")
            rows.append(_row_sa(k, c_k, Delta, c, chi, float("nan"), 1, 0.0,
                                rounds, stall, float("nan"), it_t, case, S=S,
                                sa_mode=mode, sa_solves=ledger.spent,
                                sa_anchored=c.get("anchored", False),
                                sa_event=sa_event))
            print(f"[k={k}] CERTIFIED STOP: chi+eta_g={bound_k:.3e}"
                  f"{'  (anchored gradient)' if case.mode_A else ''}",
                  flush=True)
            break
        if args.rel_tol > 0 and bound_k <= args.rel_tol * S:
            status = "certified_critical_relative"
            rows.append(_row_sa(k, c_k, Delta, c, chi, float("nan"), 1, 0.0,
                                rounds, stall, float("nan"), it_t, case, S=S,
                                sa_mode=mode, sa_solves=ledger.spent,
                                sa_anchored=c.get("anchored", False),
                                sa_event=sa_event))
            break
        if stall:
            certified_run = False
            stall_iters.append(k)

        # ---------------- terminal refinement ------------------------------
        chi_small = chi <= args.terminal_refine_chi_frac * args.tol
        if args.terminal_refine:
            if should_terminal_refine(chi, c["eta_g"], args.tol,
                                      args.terminal_refine_chi_frac):
                if not in_terminal_refine:
                    print(f"[k={k}] -> TERMINAL REFINEMENT: chi={chi:.3e}, "
                          f"only eta_g={c['eta_g']:.3e} blocks the "
                          f"certificate (need <= {args.tol - chi:.3e})",
                          flush=True)
                    tr_eta_hist = []
                in_terminal_refine = True
            elif in_terminal_refine and not chi_small:
                in_terminal_refine = False

        if in_terminal_refine:
            mode = "refine"
            terminal_refine_iters.append(k)
            tr_eta_hist.append(float(c["eta_g"]))
            need = args.tol - chi
            pat = max(1, args.terminal_refine_patience)
            plateau = False
            if len(tr_eta_hist) > pat:
                old, new = tr_eta_hist[-(pat + 1)], float(c["eta_g"])
                plateau = ((old - new) / max(old, 1e-300)
                           < args.terminal_refine_min_gain)
            # ---- [SA] E4: terminal shortfall -> R3 anchored terminal test --
            # E4 fires on the SHORTFALL regime itself (chi <= tol/2 <
            # chi + eta_g) once it has lasted --r3_patience refine iterations,
            # so a run whose certificate is still creeping down asks for the
            # solve instead of refining until the plateau test triggers.
            # --r3_when plateau fires E4 only after the eta_g plateau test.
            shortfall_ready = len(tr_eta_hist) >= max(1, args.r3_patience)
            want_r3 = plateau if args.r3_when == "plateau" else shortfall_ready
            fire_r3 = ("E4" in trig and "R3" in roles and ledger.can_spend()
                       and want_r3 and not case.anchors_disabled)
            if fire_r3:
                ok_stop = False
                while True:
                    a = store.add(c_k, "R3", k, note="E4 terminal shortfall")
                    got = store.anchored_gradient(c_k) if a else None
                    if got is None:
                        break
                    g_a, eg_h, _ = got
                    if not anchor_consistent(c, g_a, eg_h, k):
                        break
                    chi_a = criticality(case, c_k, g_a, Delta, args)
                    bound_a = chi_a + eg_h
                    r3_attempts.append(dict(k=int(k), level=int(store.level),
                                            chi_a=float(chi_a),
                                            eta_g_h=float(eg_h),
                                            bound=float(bound_a)))
                    print(f"      [SA] R3 anchored terminal test: chi_a="
                          f"{chi_a:.3e} + eta_g^h={eg_h:.3e} = "
                          f"{bound_a:.3e} vs tol={args.tol:.1e}", flush=True)
                    if bound_a <= args.tol:
                        ok_stop = True
                        break
                    if not (gain.check("R3", c_k, eg_h)
                            and ledger.can_spend() and store.escalate()):
                        break
                if ok_stop:
                    status = "certified_critical_anchored"
                    best.update(bound=float(bound_a), k=k,
                                point=list(map(float, c_k)))
                    rows.append(_row_sa(k, c_k, Delta, c, chi, float("nan"),
                                        1, 0.0, rounds, stall, float("nan"),
                                        it_t, case, S=S, sa_mode="refine",
                                        sa_solves=ledger.spent, sa_anchored=1,
                                        sa_event="R3"))
                    print(f"[k={k}] CERTIFIED STOP (anchored): "
                          f"chi_a+eta_g^h={bound_a:.3e} <= tol", flush=True)
                    break
                sa_event = "R3"
            for _ in range(max(1, args.terminal_refine_rounds)):
                refine_at(case, net, c_k, args, device)
            case.net_changed()                                    # [SA]
            case.register(c_k)                                    # [SA]
            c = case.certify(net, c_k, args)
            chi = criticality(case, c_k, c["g"], Delta, args)
            S, S_src = gate_scale(c, args, curv_max)
            print(f"[k={k}] refine-only: eta_g={c['eta_g']:.3e} "
                  f"(target {max(args.tol - chi, 0.0):.3e}) chi={chi:.3e} "
                  f"bound={chi + c['eta_g']:.3e} "
                  f"({time.time()-it_t:.1f}s)", flush=True)
            rows.append(_row_sa(k, c_k, Delta, c, chi, float("nan"), 0, 0.0,
                                rounds, stall, float("nan"), it_t, case, S=S,
                                mode="refine", sa_mode="refine",
                                sa_solves=ledger.spent,
                                sa_anchored=c.get("anchored", False),
                                sa_event=sa_event))
            if plateau and not fire_r3:
                bf = budget_first("eta_g plateau", k, c, chi, Delta, S, True)
                if bf is not None and bf["certified"]:
                    status = "certified_critical_anchored"
                    best.update(bound=float(bf["bound"]), k=k,
                                point=list(map(float, c_k)))
                    rows.append(_row_sa(k, c_k, Delta, c, chi, float("nan"),
                                        1, 0.0, rounds, stall, float("nan"),
                                        it_t, case, S=S, sa_mode="refine",
                                        sa_solves=ledger.spent, sa_anchored=1,
                                        sa_event="R3-bf"))
                    print(f"[k={k}] CERTIFIED STOP (anchored, budget-first): "
                          f"{bf['bound']:.3e} <= tol", flush=True)
                    break
                if bf is not None:
                    tr_eta_hist = []          # anchors changed the certificate
                    sa_event = "R3-bf"
                    continue
                status = "eta_g_plateau"
                abstained_with_budget = ledger.remaining()
                print(f"[k={k}] TERMINATE: eta_g plateau; eta_g="
                      f"{c['eta_g']:.3e} vs required {max(need,0.0):.3e}. "
                      f"Surrogate CAPACITY limit"
                      f"{' (solve budget exhausted)' if not ledger.can_spend() else ''}.",
                      flush=True)
                break
            continue
        mode = "tr" if case.mode_A is None else "modeA"

        # ---------------- futility / race ----------------------------------
        thr = gate_thr(chi, Delta, S)
        deficit = c["eta_g"] / max(thr, 1e-300)
        if stall and prev_eta_g is not None and deficit > 1.0:
            q = c["eta_g"] / max(prev_eta_g, 1e-300)
            n_close = (float("inf") if q >= 1.0
                       else math.log(deficit) / math.log(1.0 / q))
        else:
            n_close = 0.0
        prev_eta_g = c["eta_g"]
        if last_accepted or not stall:
            streak = 0
        elif n_close > args.max_close_iters:
            streak += 1
        else:
            streak = 0
        prev_deficit = deficit

        # ---- [SA] E1: the race test -------------------------------------
        # 'race' (default): the race test -- the deficit d_k = eta_g/threshold
        # is dimensionless; E1 fires when it rises --race_patience consecutive
        # iterations with the gate still violated after the refinement budget
        # (stall) and the last step rejected.  Near genuine convergence this
        # path is not reached (the terminal-refinement branch and E4 own the
        # regime chi <= chi_frac*tol), and the floored gate bounds the demand
        # from below, so a deficit rise here means refinement is losing.
        # 'legacy': additionally requires Delta < chi -- a control-space
        # radius against a gradient-scale criticality.
        if getattr(args, "e1_guard", "race") == "legacy":
            in_regime = bool(stall and Delta < chi and not last_accepted)
        else:
            in_regime = bool(stall and not last_accepted)
        if race.update(deficit, in_regime) and "E1" in trig \
                and "R2" in roles and case.mode_A is None \
                and ledger.can_spend() and not gain.is_disabled("R2", c_k):
            a = store.add(c_k, "R2", k, note="E1 lost race")
            got = store.anchored_gradient(c_k) if a else None
            if got is not None and anchor_consistent(c, *got[:2], k):
                g_a, eg_h, _ = got
                gain.check("R2", c_k, eg_h)
                case.enter_mode_A(c_k, g_a, eg_h, c["g"])
                mode_A_iters.append(k)
                sa_event = "R2"
                race.reset()
                print(f"      [SA] E1 lost race (deficit {deficit:.1f}) -> "
                      f"MODE A: eta_g {c['eta_g']:.3e} -> {eg_h:.3e}",
                      flush=True)
                c = case.certify(net, c_k, args)
                chi = criticality(case, c_k, c["g"], Delta, args)
                S, S_src = gate_scale(c, args, curv_max)
                stall = c["eta_g"] > gate_thr(chi, Delta, S)
                # the anchor replaced the gradient certificate whose deficit
                # the futility count tracks: restart the count (as after a
                # budget-first solve) and log this iteration in its new mode
                streak = 0
                mode = "tr" if case.mode_A is None else "modeA"
                if entry_test(k, c, chi, Delta, S, rounds, stall, it_t, mode, sa_event):
                    status = ("certified_critical_anchored" if case.mode_A is not None
                              else "certified_critical")
                    break

        dmin_eff = effective_delta_min(args, case, c_k)
        if Delta < dmin_eff:
            # ---- [SA] E3: a stalled collapse is an information failure, not
            # an optimizer failure -- anchor and restart the radius once.
            if (not chi_small and "E3" in trig and "R2" in roles
                    and case.mode_A is None and ledger.can_spend()
                    and not gain.is_disabled("R2", c_k)):
                a = store.add(c_k, "R2", k, note="E3 stalled collapse")
                got = store.anchored_gradient(c_k) if a else None
                if got is not None and anchor_consistent(c, *got[:2], k):
                    g_a, eg_h, _ = got
                    gain.check("R2", c_k, eg_h)
                    case.enter_mode_A(c_k, g_a, eg_h, c["g"])
                    mode_A_iters.append(k)
                    Delta = max(min(args.delta0, 100 * dmin_eff), 10 * dmin_eff)
                    streak = 0          # new gradient certificate: restart the futility count
                    print(f"      [SA] E3 stalled collapse -> MODE A and "
                          f"radius restart to {Delta:.3e}", flush=True)
                    rows.append(_row_sa(k, c_k, Delta, c, chi, float("nan"),
                                        0, 0.0, rounds, stall, float("nan"),
                                        it_t, case, S=S, sa_mode="modeA",
                                        sa_solves=ledger.spent,
                                        sa_anchored=c.get("anchored", False),
                                        sa_event="R2"))
                    continue
            status = ("radius_collapse_critical" if chi_small
                      else "radius_collapse_stalled")
            print(f"[k={k}] TERMINATE: Delta={Delta:.2e} < {dmin_eff:.2e} "
                  f"({status}); best bound {best['bound']:.3e}", flush=True)
            break
        if args.max_hours > 0 and (time.time() - t0) > args.max_hours * 3600:
            status = "time_budget"
            break
        if streak >= args.stall_patience:
            bf = budget_first("futility", k, c, chi, Delta, S, chi_small)
            if bf is not None and bf["certified"]:
                status = "certified_critical_anchored"
                best.update(bound=float(bf["bound"]), k=k,
                            point=list(map(float, c_k)))
                rows.append(_row_sa(k, c_k, Delta, c, chi, float("nan"), 1,
                                    0.0, rounds, stall, float("nan"), it_t,
                                    case, S=S, sa_mode=mode,
                                    sa_solves=ledger.spent, sa_anchored=1,
                                    sa_event="R3-bf"))
                print(f"[k={k}] CERTIFIED STOP (anchored, budget-first): "
                      f"{bf['bound']:.3e} <= tol", flush=True)
                break
            if bf is not None:
                streak = 0
                sa_event = f"{bf['role']}-bf"
                c = case.certify(net, c_k, args)
                chi = criticality(case, c_k, c["g"], Delta, args)
                S, S_src = gate_scale(c, args, curv_max)
                stall = c["eta_g"] > gate_thr(chi, Delta, S)
                mode = "tr" if case.mode_A is None else "modeA"
                if bf["role"] == "R2" and entry_test(k, c, chi, Delta, S, rounds, stall,
                                                     it_t, mode, sa_event):
                    status = ("certified_critical_anchored" if case.mode_A is not None
                              else "certified_critical")
                    break
            else:
                status = "certification_futile"
                abstained_with_budget = ledger.remaining()
                print(f"[k={k}] TERMINATE: gate unreachable -- deficit "
                      f"d={deficit:.1f}, projected {n_close:.0f} more "
                      f"iterations", flush=True)
                break

        # ---------------- subproblem ---------------------------------------
        c_cand, pred, info = solve_subproblem(case, net, c_k, Delta, args,
                                              device, k=k)
        if info.get("fallback_used"):
            fallback_iters.append(k)
        if pred <= 0:
            pred_zero_iters.append(k)
            Delta *= gsh
            refine_at(case, net, c_k, args, device)
            case.net_changed()                                    # [SA]
            rows.append(_row_sa(k, c_k, Delta, c, chi, float("nan"), 0, pred,
                                rounds, stall, float("nan"), it_t, case, S=S,
                                info=info, sa_mode=mode,
                                sa_solves=ledger.spent,
                                sa_anchored=c.get("anchored", False),
                                sa_event=sa_event))
            continue

        # ---------------- candidate model + objective gate -----------------
        net_cand = copy.deepcopy(net)
        net_cand._ref_state = None
        refine_at(case, net_cand, c_cand, args, device)
        case.net_changed()                                        # [SA]
        case.register(c_k, c_cand)                                # [SA]
        cc = case.certify(net_cand, c_cand, args)
        jr = 0
        while (max(c["eta_J"], cc["eta_J"]) > kJ * pred
               and jr < args.max_refine_rounds):
            if c["eta_J"] > kJ * pred:
                refine_at(case, net, c_k, args, device)
                case.net_changed()                                # [SA]
                c = case.certify(net, c_k, args)
            if cc["eta_J"] > kJ * pred:
                refine_at(case, net_cand, c_cand, args, device)
                cc = case.certify(net_cand, c_cand, args)
            jr += 1
        if max(c["eta_J"], cc["eta_J"]) > kJ * max(pred, 1e-16):
            certified_run = False
            if k not in stall_iters:
                stall_iters.append(k)

        # ---------------- pessimistic acceptance ---------------------------
        # [SA] ared uses the SURROGATE objective J_theta (not the corrected
        # model m^A): the theory's acceptance numerator is built from J_theta
        # and the objective certificates, while pred is the model decrease.
        ared_raw = c.get("J_theta", c["J"]) - cc.get("J_theta", cc["J"])
        ared_lo = ared_raw - c["eta_J"] - cc["eta_J"]
        rho, rho_raw, noise_reject = classify_rejection(
            ared_raw, c["eta_J"], cc["eta_J"], pred, eta1)
        step = np.linalg.norm(np.asarray(c_cand) - np.asarray(c_k))
        curv = float(np.linalg.norm(np.asarray(cc["g"]) - np.asarray(c["g"]))
                     / max(step, 1e-16))
        if np.isfinite(curv) and curv > 0:
            curv_max = curv if curv_max is None else max(curv_max, curv)
        # ---- the two observable curvatures (observable Cauchy condition) -
        # kappa_C: smallest kappa for which the observed pred satisfies the
        #          Cauchy floor pred >= (beta/2) chi min(Delta, chi/kappa, chi)
        #          (0 when the curvature-free floor already holds);
        # kappa_s: 2|R^m|/||s||^2 with R^m = m(c+s) - m(c) - <g_m, s> the
        #          model's Taylor remainder along the step; in surrogate mode
        #          m = J_theta and pred = m(c) - m(c+s), in mode A the linear
        #          correction cancels in R^m, so -pred - <g_m, s> is exact in
        #          both modes with g_m = c["g"] (the mode's model gradient).
        beta_c = float(getattr(args, "cauchy_beta", 1.0))
        floor_free = 0.5 * beta_c * chi * min(Delta, chi)
        kappa_C = (0.0 if pred >= floor_free
                   else beta_c * chi * chi / (2.0 * max(pred, 1e-300)))
        Rm = -float(pred) - float(np.dot(np.asarray(c["g"], float),
                                         np.asarray(c_cand, float)
                                         - np.asarray(c_k, float)))
        kappa_s = 2.0 * abs(Rm) / max(float(step) ** 2, 1e-32)
        if np.isfinite(kappa_C):
            kappa_C_max = max(kappa_C_max, float(kappa_C))
        if np.isfinite(kappa_s):
            kappa_s_max = max(kappa_s_max, float(kappa_s))
        acc = int(rho >= eta1)
        last_accepted = bool(acc)
        noise_reject = bool(noise_reject and not acc)
        # ---- demand-aware E2: is the objective certificate or pred the
        # obstacle?  A state anchor that shrinks both eta_J by g_exp can flip
        # the rejection only if g_exp*sum_etaJ <= (rho_raw - eta1)*pred.
        eta_J_cand_k = float(cc["eta_J"])
        sum_etaJ_k = float(c["eta_J"] + cc["eta_J"])
        if noise_reject:
            g_exp = float(getattr(args, "r1_gain_expect", 0.05))
            flip = g_exp * sum_etaJ_k <= max(rho_raw - eta1, 0.0) * max(pred, 1e-300)
            e2_feasible = int(flip)
        # ---- [SA] E2: noise-dominated rejection streak -> R1 next iterate --
        streak_hit = noise_mon.update(noise_reject, bool(acc))
        if getattr(args, "ej_policy", "demand") == "demand" and noise_reject \
                and e2_feasible == 0:
            # pred-limited: a state anchor cannot flip this rejection
            e2_suppressed_k = 1
            e2_suppressed_iters.append(k)
            dead_zone_streak += 1
            streak_hit = False
            print(f"      [SA] E2 suppressed at k={k}: pred-limited rejection "
                  f"(sum eta_J={sum_etaJ_k:.2e}, (rho_raw-eta1)*pred="
                  f"{max(rho_raw-eta1,0.0)*pred:.2e}, expected gain "
                  f"{g_exp:g}); dead-zone streak {dead_zone_streak}",
                  flush=True)
        elif acc or not noise_reject:
            dead_zone_streak = 0
        if "E2" in trig and "R1" in roles and streak_hit \
                and ledger.can_spend() and not gain.is_disabled("R1", c_k):
            r1_pending = True
            print(f"      [SA] E2 noise streak -> R1 recentering scheduled",
                  flush=True)
        if acc:
            noise_retries = 0
            c_k, net = np.asarray(c_cand, float), net_cand
            Delta = Delta * gex if rho >= eta2 else Delta
            if case.mode_A is not None:                           # [SA]
                case.leave_mode_A()
                print(f"      [SA] mode A released after accepted step",
                      flush=True)
        elif noise_reject and noise_retries < args.noise_retry:
            noise_retries += 1
            noise_reject_iters.append(k)
            refine_at(case, net, c_k, args, device)
            case.net_changed()                                    # [SA]
        else:
            noise_retries = 0
            Delta *= gsh
            refine_at(case, net, c_k, args, device)
            case.net_changed()                                    # [SA]

        rows.append(_row_sa(k, c_k, Delta, c, chi, rho, acc, pred, rounds,
                            stall, curv, it_t, case, S=S, info=info, mode=mode,
                            rho_raw=rho_raw, noise_reject=noise_reject,
                            sa_mode=mode, sa_solves=ledger.spent,
                            sa_anchored=c.get("anchored", False),
                            sa_event=sa_event,
                            kappa_C=float(kappa_C), kappa_s=float(kappa_s),
                            eta_J_cand=eta_J_cand_k, sum_etaJ=sum_etaJ_k,
                            e2_feasible=e2_feasible,
                            e2_suppressed=e2_suppressed_k))
        # ---- value dead zone (demand-aware E2) ------------------------------
        if (getattr(args, "ej_policy", "demand") == "demand"
                and dead_zone_streak >= int(getattr(args, "dead_zone_patience", 3))):
            bf = budget_first("value dead zone", k, c, chi, Delta, S,
                              bool(chi <= args.terminal_refine_chi_frac * args.tol))
            if bf is not None and bf["certified"]:
                status = "certified_critical_anchored"
                best.update(bound=float(bf["bound"]), k=k,
                            point=list(map(float, c_k)))
                print(f"[k={k}] CERTIFIED STOP (anchored, budget-first): "
                      f"{bf['bound']:.3e} <= tol", flush=True)
                break
            if bf is not None:
                dead_zone_streak = 0
                if bf["role"] == "R2":      # mode A entry: restart the futility count
                    streak = 0
                print(f"      [SA] dead zone: {bf['role']} spent, continuing",
                      flush=True)
            else:
                status = "value_dead_zone"
                abstained_with_budget = ledger.remaining()
                print(f"[k={k}] TERMINATE: value dead zone -- {dead_zone_streak} "
                      f"consecutive pred-limited width rejections at chi="
                      f"{chi:.3e} (tol {args.tol:.1e}); best bound "
                      f"{best['bound']:.3e}", flush=True)
                break
        print(f"[k={k:2d}] |c|={np.linalg.norm(c_k):8.4f} D={Delta:.2e} "
              f"chi={chi:.3e} eta_g={c['eta_g']:.3e} rho={rho: .3f} "
              f"acc={acc} mode={mode} solves={ledger.spent} "
              f"({time.time()-it_t:.1f}s)", flush=True)

    wall = time.time() - t0

    # ---------------- best certified iterate ------------------------------
    terminal_point = list(map(float, c_k))
    terminal_bound_at_stop = (float(rows[-1]["chi"] + rows[-1]["eta_g"])
                              if rows else None)
    returned = "terminal"
    best_path = os.path.join(args.outdir, "model_best.pt")
    if (getattr(args, "return_best", True)
            and status not in ("certified_critical",
                               "certified_critical_anchored",
                               "certified_critical_relative",
                               "gap_target_reached")
            and best["point"] is not None
            and terminal_bound_at_stop is not None
            and best["bound"] < terminal_bound_at_stop
            and os.path.exists(best_path)):
        try:
            net.load_state_dict(torch.load(best_path, map_location=device))
            net._ref_state = None
            case.net_changed()                                    # [SA]
            c_k = np.asarray(best["point"], dtype=float)
            returned = "best"
            print(f"[return] restoring BEST certified iterate k={best['k']}: "
                  f"bound {best['bound']:.3e}", flush=True)
        except Exception as exc:                       # noqa: BLE001
            print(f"[return] could not restore best iterate "
                  f"({type(exc).__name__})", flush=True)

    eta_g_probe = None
    if args.probe_rounds > 0:
        probe_net = copy.deepcopy(net)
        best_probe = case.certify(probe_net, c_k, args)["eta_g"]
        for _ in range(args.probe_rounds):
            refine_at(case, probe_net, c_k, args, device)
            case.net_changed()                                    # [SA]
            best_probe = min(best_probe,
                             case.certify(probe_net, c_k, args)["eta_g"])
        eta_g_probe = float(best_probe)
        del probe_net

    case.want_hessian = True
    case.register(c_k)                                            # [SA]
    cfin = case.certify(net, c_k, args)
    chi_fin = criticality(case, c_k, cfin["g"], Delta, args)
    S_fin, S_fin_src = gate_scale(cfin, args, curv_max)
    returned_bound = float(chi_fin + cfin["eta_g"])
    gap = certify_gap(cfin, args, chi_fin, case=case, net=net, c=c_k)
    val = case.validate(net, c_k, args, device)

    summary = dict(
        case=case.name, p=case.p, status=status,
        terminal_certificate=bool(status in ("certified_critical",
                                             "certified_critical_anchored")),
        terminal_certificate_anchored=bool(
            status == "certified_critical_anchored"),
        terminal_certificate_relative=bool(
            status == "certified_critical_relative"),
        gates_held_all_iters=bool(certified_run),
        gate_stall_iters=stall_iters,
        certified_run=bool(status in ("certified_critical",
                                      "certified_critical_anchored")),
        c_final=list(map(float, c_k)),
        terminal_bound=terminal_bound_at_stop,
        best_certified_bound=best["bound"], best_iter=best["k"],
        best_point=(list(map(float, best["point"]))
                    if best["point"] is not None else None),
        returned_iterate=returned, returned_bound=returned_bound,
        terminal_point=terminal_point,
        eta_g_final=cfin["eta_g"], eta_J_final=cfin["eta_J"],
        chi_final=float(chi_fin),
        n_parameters=int(n_par), width=int(args.width), depth=int(args.depth),
        eta_g_floor=float(min(r["eta_g"] for r in rows)) if rows else None,
        eta_J_floor=float(min(r["eta_J"] for r in rows)) if rows else None,
        chi_min=float(min(r["chi"] for r in rows)) if rows else None,
        offline_seconds=float(t_off), eta_g_probe=eta_g_probe,
        gate_scale_mode=args.gate_scale_mode,
        gate_scale_S_final=float(S_fin), gate_scale_source=S_fin_src,
        inner_method_resolved=resolve_inner_method(args.inner_method,
                                                   warn=False),
        pred_zero_iters=pred_zero_iters, inner_fallback_iters=fallback_iters,
        terminal_refine_iters=terminal_refine_iters,
        eta_g_required=float(max(args.tol - chi_fin, 0.0)),
        noise_reject_iters=noise_reject_iters,
        delta_min_effective=float(effective_delta_min(args, case, c_k)),
        delta_final=float(Delta),
        control_basis=getattr(case, "basis_note", "unspecified"),
        optimality_gap=gap,
        iters=len(rows), accepts=int(sum(r["accepted"] for r in rows)),
        wall_seconds=wall,
        seed=int(args.seed),
        offline_scale=float(scale),
        frozen_surrogate=bool(frozen),
        e1_guard=str(getattr(args, "e1_guard", "race")),
        # ---- event-layer rules ------------------------------------------
        abstain_policy=getattr(args, "abstain_policy", "budget_first"),
        ej_policy=getattr(args, "ej_policy", "demand"),
        r1_gain_expect=float(getattr(args, "r1_gain_expect", 0.05)),
        abstained_with_budget=abstained_with_budget,
        e2_suppressed_iters=e2_suppressed_iters,
        budget_first_events=budget_first_events,
        kappa_hat=dict(kappa_C_max=float(kappa_C_max),
                       kappa_s_max=float(kappa_s_max),
                       kappa_hat=float(max(kappa_C_max, kappa_s_max))),
        constants=dict(eta1=eta1, eta2=eta2, kappa_g=kg, kappa_J=kJ,
                       tol=args.tol),
        validation=val,
        # ------------------------------------------------------------ [SA]
        sa=dict(enabled=bool(args.solve_budget > 0),
                roles=sorted(roles), triggers=sorted(trig),
                gain_theta=float(args.gain_theta),
                solver_case=store.sol.name, solver_level=int(store.level),
                mode_A_iters=mode_A_iters, r3_attempts=r3_attempts,
                r3_when=str(args.r3_when), r3_patience=int(args.r3_patience),
                consistency=dict(consistency),
                anchors_disabled=bool(case.anchors_disabled),
                anchored_rows=int(sum(r["sa_anchored"] for r in rows)),
                **ledger.summary()),
        args=vars(args))
    with open(os.path.join(args.outdir, "summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2, default=float)
    if rows:
        with open(os.path.join(args.outdir, "log.csv"), "w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    torch.save(net.state_dict(), os.path.join(args.outdir, "model_final.pt"))
    _plot(rows, args, case)
    case.extra_plots(net, c_k, args, device, args.outdir)
    print(json.dumps({k: v for k, v in summary.items() if k != "args"},
                     indent=2, default=float))
    return summary

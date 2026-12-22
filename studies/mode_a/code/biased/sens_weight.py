"""Sensitivity-poor surrogate: down-weight the sensitivity residuals in the PINN loss.

The supplement trains and refines the parametric PINN with
cpitr_core.weighted_residual_loss(r, rv_list, args), where r is the residual of
the state equation and rv_list are the residuals of the p sensitivity equations
(the c-derivatives of the state, obtained by automatic differentiation of the
network).  install(w) replaces that function by one that multiplies every
sensitivity term by w, in both forms of the loss (certificate-weighted and flat):

    certificate-weighted:  p * mean(r^2)/|r| + w * sum_k mean(rv_k^2)/|rv_k|
    flat:                  mean(r^2)        + w * sum_k mean(rv_k^2)

w = 1 is the supplement's loss.  With w < 1 the network fits the state as before
but its c-derivatives, hence the surrogate gradient g_theta, are trained less: the
state residual (and the objective certificate eta_J) stays small while the
sensitivity residuals (and the gradient certificate eta_g, and in general the
actual gradient error) grow.  The certificates themselves are unchanged: they are
a posteriori bounds computed from the residuals of whatever network is used, so
they stay valid for any w.

The function must be installed before the case modules are imported (they bind
the name at import); modules already imported are patched as well.
"""
from __future__ import annotations

import sys

_INSTALLED = {}


def install(w: float, verbose: bool = True):
    import torch
    import cpitr_core

    if "w" in _INSTALLED:
        if _INSTALLED["w"] != w:
            raise RuntimeError(f"sensitivity weight already installed as {_INSTALLED['w']}")
        return
    w = float(w)

    def weighted_residual_loss(r, rv_list, args):
        if not getattr(args, "cert_weighted_loss", True):
            return torch.mean(r ** 2) + w * sum(torch.mean(q ** 2) for q in rv_list)
        eps = 1e-12
        p_ = max(len(rv_list), 1)
        n0 = torch.sqrt(torch.mean(r ** 2)).detach().clamp_min(eps)
        loss = float(p_) * torch.mean(r ** 2) / n0
        for q in rv_list:
            nk = torch.sqrt(torch.mean(q ** 2)).detach().clamp_min(eps)
            loss = loss + w * (torch.mean(q ** 2) / nk)
        return loss

    weighted_residual_loss.__doc__ = f"supplement loss with the sensitivity terms weighted by w = {w:g}"
    original = cpitr_core.weighted_residual_loss
    cpitr_core.weighted_residual_loss = weighted_residual_loss
    patched = ["cpitr_core"]
    for name, mod in list(sys.modules.items()):
        # only modules that imported the supplement's function by name (case modules)
        if mod is not None and name != "cpitr_core" and getattr(mod, "__dict__", {}).get("weighted_residual_loss") is original:
            mod.weighted_residual_loss = weighted_residual_loss
            patched.append(name)
    _INSTALLED["w"] = w
    if verbose:
        print(f"[sens] sensitivity terms of the PINN loss weighted by w = {w:g} (patched: {', '.join(patched)})",
              flush=True)
    return weighted_residual_loss

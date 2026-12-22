#!/usr/bin/env python3
"""Continuum (quadrature-free) evaluation of the C3 network certificate.

Inside the loop the network certificates are evaluated by the midpoint rule
on the certification grid, without a bound on the quadrature error.  This
script re-evaluates the terminal certificate chi_theta + eta_g of C3 at the
returned control of the SA-CPITR run with every integral replaced by a
validated enclosure (a midpoint sum plus a rigorous bound on its remainder).
It supports the statement of the paper's certificate-validity paragraph and
of its appendix on exact verification that the C3 network terminal
certificate also holds for the exact integrals.

Steps
-----
1. The network is read from model_final.pt WITHOUT torch (the checkpoint is
   a zip archive holding a pickled state_dict; the tensors are rebuilt with
   numpy); the control, alpha and n_cert come from the run's summary.json.
2. The logged grid certificate (chi, eta_g on the n_cert midpoints) is
   reproduced from the weights; the script stops unless it matches to 1e-8
   relative, so a wrong network, input scaling or constant cannot go
   unnoticed.
3. (A) Global a-priori bound: sup norms of N, N', ..., N'''' from the weight
   row sums and the sup norms of the tanh derivatives, then of the masked
   network v = x(1-x) N, of rho, rho', rho'' and of (rho^2)'', and the
   midpoint-rule remainder h^2/24 ||(rho^2)''||_inf on the certification grid
   (h = 1/n_cert).  Rigorous, but many orders of magnitude too large to be
   useful; recorded for comparison.
4. (B) Validated enclosures on N uniform cells: interval Taylor jets
   (x-order <= 3, first order in one control direction) of the network are
   pushed through the affine layers, tanh (exact ranges of its derivative
   polynomials), the mask and the residual rho = v'' - v^3 + z.  They give
   rigorous cell enclosures of rho, rho', of the tangent residuals rho_j,
   rho_j', of the misfit v - u_d and of the tangents omega_j; with the
   midpoint values (degenerate intervals of the same jets),

       int f  in  [ sum h f(mid) - R, sum h f(mid) + R ],  R = sum h^2/4 sup|f'|,

   bounds ||rho||^2, ||rho_j||^2, ||v - u_d||^2 and ||omega_j||^2 from above
   and <v - u_d, omega_j> from both sides.  The C3 majorants (C_F = 1/pi,
   C_inf = 1/sqrt 2, as in src/case3_semilinear1d.py) then give upper bounds
   on eta_g, on chi_theta (the problem is unconstrained, chi = |g|) and on
   the terminal bound; every majorant formula is nondecreasing in its
   arguments, so each assembled number is an upper bound.

numpy only (no torch, no GPU).  The run time is linear in the number of
cells, about 7 to 13 s per 1000 cells on one CPU core, i.e. roughly 15 to 30
minutes for the default cell counts 10000 20000 40000 80000; --workers N
distributes the cells of each count over N processes (the result is bitwise
identical: the per-chunk sums are accumulated in the same order).  The
self-test takes about a minute.

The torch-free checkpoint reader `weights_from_pt` is also used by
analysis/state_bands.py.

Usage (from the root of the supplement):

    python analysis/network_quadrature_bound.py                      # all cell counts
    python analysis/network_quadrature_bound.py --cells 10000 --workers 2
    python analysis/network_quadrature_bound.py --selftest           # checks the interval jets

Input : data/campaign/sa_cpitr/case3_semilinear1d/{summary.json,model_final.pt}
Output: results/checks/network_quad_bound_case3.json
        (data/derived/checks/network_quad_bound_case3.json is this output for
        the default arguments)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pickle
import sys
import time
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PI = math.pi
CF_1D = 1.0 / PI                  # Friedrichs constant of (0,1)
CINF = 1.0 / math.sqrt(2.0)       # L-infinity constant used by C3 (src/case3_semilinear1d.py)
TOL = 1e-4                        # terminal tolerance of the campaign
KX = 3                            # x-order kept in the jets (rho' needs v''', i.e. N''')
# tanh^(m) as a polynomial in t = tanh: coefficients of t^0, t^1, ...
TANH_POLY = {0: [0.0, 1.0], 1: [1.0, 0.0, -1.0], 2: [0.0, -2.0, 0.0, 2.0],
             3: [-2.0, 0.0, 8.0, 0.0, -6.0], 4: [0.0, 16.0, 0.0, -40.0, 0.0, 24.0]}
# sup |tanh^(m)| over the real line
S_CONST = {1: 1.0, 2: 4.0 / (3.0 * math.sqrt(3.0)), 3: 2.0, 4: 4.085886}


# ------------------------------------------------------------ torch-free .pt reader
_DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64,
       "IntStorage": np.int32, "HalfStorage": np.float16, "BoolStorage": np.bool_}


class _Storage:
    def __init__(self, name):
        self.name = name


def load_pt(path):
    """state_dict saved by torch.save (zip format) -> {name: ndarray}."""
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                def rebuild(storage, offset, size, stride, *a):
                    if len(size) == 0:
                        return storage[offset]
                    return np.lib.stride_tricks.as_strided(
                        storage[offset:], shape=size,
                        strides=[s * storage.itemsize for s in stride]).copy()
                return rebuild
            if mod == "torch._utils" and name == "_rebuild_parameter":
                return lambda data, requires_grad, hooks: data
            if mod == "torch" and name.endswith("Storage"):
                return _Storage(name)
            if mod == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"unexpected global {mod}.{name}")

        def persistent_load(self, pid):
            _, st, key, _, _ = pid
            return np.frombuffer(z.read(f"{root}/data/{key}"), dtype=_DT[st.name]).copy()

    return U(z.open(f"{root}/data.pkl")).load()


def weights_from_pt(path):
    """(weights, biases) of the tanh MLP in a checkpoint, in layer order, float64."""
    sd = load_pt(path)
    keys = sorted([k for k in sd if k.endswith("weight")], key=lambda s: int(s.split(".")[-2]))
    return ([np.asarray(sd[k], float) for k in keys],
            [np.asarray(sd[k.replace("weight", "bias")], float) for k in keys])


# ------------------------------------------------------------ intervals
class I:
    """Interval arrays: lo <= hi elementwise."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        lo = np.asarray(lo, float)
        self.lo = lo
        self.hi = lo.copy() if hi is None else np.asarray(hi, float)

    def __add__(self, o):
        if isinstance(o, I):
            return I(self.lo + o.lo, self.hi + o.hi)
        return I(self.lo + o, self.hi + o)
    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + (-o if isinstance(o, I) else -o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, I):
            p = np.stack([self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi])
            return I(p.min(0), p.max(0))
        o = np.asarray(o, float)
        a, b = self.lo * o, self.hi * o
        return I(np.minimum(a, b), np.maximum(a, b))
    __rmul__ = __mul__

    def sq(self):
        lo, hi = self.lo, self.hi
        m = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(lo ** 2, hi ** 2))
        return I(m, np.maximum(lo ** 2, hi ** 2))

    def abs_sup(self):
        return np.maximum(np.abs(self.lo), np.abs(self.hi))

    def matmul(self, W):
        """Interval vector (..., in) times real matrix W (out, in) -> (..., out)."""
        Wp, Wm = np.maximum(W, 0.0), np.minimum(W, 0.0)
        return I(self.lo @ Wp.T + self.hi @ Wm.T, self.hi @ Wp.T + self.lo @ Wm.T)


def poly_range(coef, tl, th):
    """Range of sum coef[m] t^m over [tl, th] (arrays), via critical points, widened by rounding."""
    c = np.array(coef, float)
    vals = [np.polyval(c[::-1], tl), np.polyval(c[::-1], th)]
    if c.size > 2:
        d = np.polyder(c[::-1])
        for r in np.roots(d):
            if abs(r.imag) < 1e-14:
                r = r.real
                inside = (tl <= r) & (r <= th)
                v = np.polyval(c[::-1], r)
                vals.append(np.where(inside, v, vals[0]))
    lo = np.minimum.reduce(vals); hi = np.maximum.reduce(vals)
    w = 1e-15 * (np.abs(lo) + np.abs(hi)) + 1e-300
    return I(lo - w, hi + w)


def tanh_deriv_ranges(a: I, mmax):
    """Ranges of tanh^{(m)}(a), m = 0..mmax, over the interval a (tanh is monotone)."""
    tl, th = np.tanh(a.lo), np.tanh(a.hi)
    return [poly_range(TANH_POLY[m], tl, th) for m in range(mmax + 1)]


def trig_ranges(a: I, mmax):
    """Ranges of sin^{(m)}(a) = sin(a + m pi/2), m = 0..mmax."""
    out = []
    for m in range(mmax + 1):
        lo, hi = a.lo + m * PI / 2, a.hi + m * PI / 2
        vl, vh = np.sin(lo), np.sin(hi)
        rlo, rhi = np.minimum(vl, vh), np.maximum(vl, vh)
        # critical points pi/2 + k pi inside [lo, hi]
        k1 = np.ceil((lo - PI / 2) / PI); k2 = np.floor((hi - PI / 2) / PI)
        has = k2 >= k1
        # the value at pi/2 + k pi is +1 for even k and -1 for odd k; check both parities
        even_in = has & (np.floor(k1 / 2) * 2 + (np.where(k1 % 2 == 0, k1, k1 + 1)) <= k2)
        odd_in = has & ((np.where(k1 % 2 == 1, k1, k1 + 1)) <= k2)
        rhi = np.where(even_in, 1.0, rhi); rlo = np.where(odd_in, -1.0, rlo)
        w = 1e-15
        out.append(I(rlo - w, rhi + w))
    return out


# ----------------------------------------------------------------- jets
class Jet:
    """Truncated Taylor jet in (x, eps): coefficients c[k][e] of x^k eps^e,
    k = 0..KX, e = 0..1 (eps^2 = 0), each an interval array (..., n)."""

    def __init__(self, coef):
        self.c = coef                                   # dict (k, e) -> I

    @staticmethod
    def const(val):
        z = I(np.zeros_like(np.asarray(val.lo if isinstance(val, I) else val, float)))
        c = {(k, e): z for k in range(KX + 1) for e in range(2)}
        c[(0, 0)] = val if isinstance(val, I) else I(np.asarray(val, float))
        return Jet(c)

    def __add__(self, o):
        if isinstance(o, Jet):
            return Jet({k: self.c[k] + o.c[k] for k in self.c})
        c = dict(self.c); c[(0, 0)] = c[(0, 0)] + o
        return Jet(c)
    __radd__ = __add__

    def __neg__(self):
        return Jet({k: -v for k, v in self.c.items()})

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def scale(self, s):
        return Jet({k: v * s for k, v in self.c.items()})

    def __mul__(self, o):
        if not isinstance(o, Jet):
            return self.scale(o)
        out = {}
        for (k1, e1), a in self.c.items():
            for (k2, e2), b in o.c.items():
                k, e = k1 + k2, e1 + e2
                if k > KX or e > 1:
                    continue
                t = a * b
                out[(k, e)] = out[(k, e)] + t if (k, e) in out else t
        for k in range(KX + 1):
            for e in range(2):
                out.setdefault((k, e), I(np.zeros_like(self.c[(0, 0)].lo)))
        return Jet(out)
    __rmul__ = __mul__

    def matmul(self, W, b=None):
        c = {k: v.matmul(W) for k, v in self.c.items()}
        if b is not None:
            c[(0, 0)] = c[(0, 0)] + b
        return Jet(c)

    def compose(self, deriv_ranges):
        """f(self) by Taylor expansion about the constant part; deriv_ranges[m]
        encloses f^(m) over the range of the constant part (Lagrange remainder)."""
        a0 = self.c[(0, 0)]
        delta = Jet(dict(self.c)); delta.c[(0, 0)] = I(np.zeros_like(a0.lo))
        out = Jet.const(deriv_ranges[0])
        power = None
        for m in range(1, KX + 2):
            power = delta if power is None else power * delta
            out = out + power.scale(1.0 / math.factorial(m)) * Jet.const(deriv_ranges[m])
        return out

    def dx(self, k, e=0):
        """Interval of d^k/dx^k (d/deps)^e."""
        return self.c[(k, e)] * math.factorial(k)


def x_jet(x: I):
    z = I(np.zeros_like(x.lo)); one = I(np.ones_like(x.lo))
    c = {(k, e): z for k in range(KX + 1) for e in range(2)}
    c[(0, 0)] = x; c[(1, 0)] = one
    return Jet(c)


def eps_jet(n):
    z = I(np.zeros(n)); one = I(np.ones(n))
    c = {(k, e): z for k in range(KX + 1) for e in range(2)}
    c[(0, 1)] = one
    return Jet(c)


# ------------------------------------------------------------ the C3 network
def mlp_jet(Ws, bs, xj: Jet, c_vec, jdir, scale):
    """Jet of N(x, c/scale) along x and along c_jdir (eps).  Inputs: x jet (..., 1)."""
    n = xj.c[(0, 0)].lo.shape[0]
    p = len(c_vec)
    # input jet (n, 1+p): x, then c_i/scale (+ eps/scale in direction jdir)
    cols = [xj]
    for i in range(p):
        cj = Jet.const(I(np.full(n, c_vec[i] / scale)))
        if i == jdir:
            cj = cj + eps_jet(n).scale(1.0 / scale)
        cols.append(cj)
    inp = Jet({k: I(np.stack([col.c[k].lo for col in cols], 1), np.stack([col.c[k].hi for col in cols], 1)) for k in cols[0].c})
    h = inp
    for l, (W, b) in enumerate(zip(Ws, bs)):
        a = h.matmul(W, b)
        if l < len(Ws) - 1:
            h = a.compose(tanh_deriv_ranges(a.c[(0, 0)], KX + 1))
        else:
            h = a
    return Jet({k: I(v.lo[:, 0], v.hi[:, 0]) for k, v in h.c.items()})


def z_case3(xj, c, jdir):
    """Control z = sum_j c_j sqrt2 sin((j+1) pi x); eps-part: the basis function phi_jdir."""
    out = None
    for j, cj in enumerate(c):
        arg = xj.scale((j + 1) * PI)
        s = arg.compose(trig_ranges(arg.c[(0, 0)], KX + 1))
        term = s.scale(math.sqrt(2.0) * cj)
        if j == jdir:
            term = term + (s.scale(math.sqrt(2.0)) * eps_jet(xj.c[(0, 0)].lo.shape[0]))
        out = term if out is None else out + term
    return out


def residual_jets(Ws, bs, x: I, c_vec, jdir):
    """Jets of v = x(1-x) N(x, c/2) and of the C3 residual rho = v'' - v^3 + z at x.
    The eps-parts are the tangent omega_jdir and the tangent residual rho_jdir."""
    xj = x_jet(x)
    N = mlp_jet(Ws, bs, xj, c_vec, jdir, 2.0)
    mask = xj * (1.0 - xj)
    v = mask * N
    z = z_case3(xj, c_vec, jdir)
    vxx = Jet({k: I(np.zeros_like(x.lo)) for k in v.c})
    # second x-derivative: d^2/dx^2 sum c_k x^k = sum c_k k(k-1) x^(k-2)
    for (k, e), val in v.c.items():
        if k >= 2:
            vxx.c[(k - 2, e)] = val * (k * (k - 1))
    rho = vxx - v * v * v + z
    return v, rho


def ud_case3(x: I, m=0):
    """Target u_d = 0.2 sin(pi x) (m = 0) or its derivative (m = 1), as intervals over x."""
    if m == 0:
        return trig_ranges(I(x.lo * PI, x.hi * PI), 0)[0] * 0.2
    return trig_ranges(I(x.lo * PI, x.hi * PI), 1)[1] * (0.2 * PI)


# ------------------------------------------------------- (A) global bound
def global_bound_weightnorm(Ws, bs, xcol=0):
    """Sup norms of N^(k), k = 0..4, over the domain, from the weight row sums
    and the sup norms S_CONST of the tanh derivatives (Faa di Bruno), and of
    v = x(1-x) N."""
    s = S_CONST
    L = len(Ws)
    # first hidden layer: a1' = W1 e_x exactly, a1^(k) = 0 for k >= 2
    H = {0: 1.0, 1: float(np.max(np.abs(Ws[0][:, xcol]))), 2: 0.0, 3: 0.0, 4: 0.0}
    A = {1: H[1], 2: 0.0, 3: 0.0, 4: 0.0}
    H = {0: 1.0, 1: s[1] * A[1], 2: s[2] * A[1] ** 2, 3: s[3] * A[1] ** 3, 4: s[4] * A[1] ** 4}
    for l in range(1, L - 1):
        nrm = float(np.max(np.sum(np.abs(Ws[l]), 1)))
        A = {k: nrm * H[k] for k in range(1, 5)}
        H = {0: 1.0,
             1: s[1] * A[1],
             2: s[2] * A[1] ** 2 + s[1] * A[2],
             3: s[3] * A[1] ** 3 + 3 * s[2] * A[1] * A[2] + s[1] * A[3],
             4: s[4] * A[1] ** 4 + 6 * s[3] * A[1] ** 2 * A[2] + 3 * s[2] * A[2] ** 2 + 4 * s[2] * A[1] * A[3] + s[1] * A[4]}
    nrmL = float(np.max(np.sum(np.abs(Ws[-1]), 1)))
    N = {k: nrmL * H[k] for k in range(5)}
    N[0] = nrmL * 1.0 + float(np.max(np.abs(bs[-1])))
    # v = x(1-x) N (Leibniz; sup x(1-x) = 1/4, sup|1-2x| = 1)
    V = {k: 0.25 * N[k] + k * N.get(k - 1, 0.0) + k * (k - 1) * N.get(k - 2, 0.0) for k in range(5)}
    return N, V


def global_bound_case3(V, c):
    """Sup norms of rho, rho', rho'' for rho = v'' - v^3 + z, and of (rho^2)''."""
    Z = [math.sqrt(2) * sum(abs(cj) * ((j + 1) * PI) ** m for j, cj in enumerate(c)) for m in range(3)]
    r0 = V[2] + V[0] ** 3 + Z[0]
    r1 = V[3] + 3 * V[0] ** 2 * V[1] + Z[1]
    r2 = V[4] + 6 * V[0] * V[1] ** 2 + 3 * V[0] ** 2 * V[2] + Z[2]
    return r0, r1, r2, 2 * (r0 * r2 + r1 ** 2)


# ------------------------------------------------- (B) validated evaluation
def enclose_integral(f_mid, f_cell: I, fp_cell: I, h):
    """int f in [Q - R, Q + R] with Q = sum h f(mid), R = sum h^2/4 sup_cell |f'|."""
    Q = float(np.sum(h * f_mid))
    R = float(np.sum(h ** 2 / 4.0 * fp_cell.abs_sup()))
    return Q, R


def grid_certificate(Ws, bs, c, alpha, n):
    """The run's C3 grid certificate (midpoint rule on n cells), in numpy."""
    xm = (np.arange(n) + 0.5) / n
    X = I(xm)
    g, eg = [], []
    for j in range(len(c)):
        v, rho = residual_jets(Ws, bs, X, c, j)
        if j == 0:
            r = rho.dx(0).lo
            u = v.dx(0).lo
            mis = u - 0.2 * np.sin(np.pi * xm)
            nr = math.sqrt(np.mean(r ** 2))
            um = math.sqrt(np.mean(mis ** 2))
            mu0 = CF_1D ** 2 * nr
            einf = CINF * CF_1D * nr
            Mu = 2 * np.abs(u).max() + einf
            J = 0.5 * np.mean(mis ** 2) + 0.5 * alpha * float(c @ c)
        w = v.dx(0, 1).lo
        rw = rho.dx(0, 1).lo
        mu1 = CF_1D ** 2 * (math.sqrt(np.mean(rw ** 2)) + 3 * Mu * np.abs(w).max() * mu0)
        g.append(np.mean(mis * w) + alpha * c[j])
        eg.append(mu0 * math.sqrt(np.mean(w ** 2)) + (um + mu0) * mu1)
    g = np.array(g)
    return dict(res=nr, J=J, chi=float(np.linalg.norm(g)), eta_g=float(np.sqrt(np.sum(np.square(eg)))))


def chunk_enclosures(Ws, bs, c, lo, hi):
    """Midpoint sums and remainders (and sup bounds) of all certificate integrands
    over the cells [lo_i, hi_i] of one chunk."""
    h = hi - lo
    xm = 0.5 * (lo + hi)
    Xc, Xm = I(lo, hi), I(xm)
    part = {}
    for jdir in range(len(c)):
        v_c, rho_c = residual_jets(Ws, bs, Xc, c, jdir)
        v_m, rho_m = residual_jets(Ws, bs, Xm, c, jdir)
        if jdir == 0:
            part["rho2"] = enclose_integral(rho_m.dx(0).lo ** 2, None, (rho_c.dx(0) * rho_c.dx(1)) * 2.0, h)
            ud_c, udp_c, ud_m = ud_case3(Xc), ud_case3(Xc, 1), ud_case3(Xm)
            mis_c, misp_c = v_c.dx(0) - ud_c, v_c.dx(1) - udp_c
            mis_m = v_m.dx(0).lo - ud_m.lo
            part["mis2"] = enclose_integral(mis_m ** 2, None, (mis_c * misp_c) * 2.0, h)
            part["v_sup"] = float(np.max(v_c.dx(0).abs_sup()))
            part["rho_sup"] = float(np.max(rho_c.dx(0).abs_sup()))
        om_c, omp_c, om_m = v_c.dx(0, 1), v_c.dx(1, 1), v_m.dx(0, 1).lo
        rj_c, rjp_c, rj_m = rho_c.dx(0, 1), rho_c.dx(1, 1), rho_m.dx(0, 1).lo
        part[f"rhoj2_{jdir}"] = enclose_integral(rj_m ** 2, None, (rj_c * rjp_c) * 2.0, h)
        part[f"om2_{jdir}"] = enclose_integral(om_m ** 2, None, (om_c * omp_c) * 2.0, h)
        mis_c = v_c.dx(0) - ud_case3(Xc)
        misp_c = v_c.dx(1) - ud_case3(Xc, 1)
        mis_m = v_m.dx(0).lo - ud_case3(Xm).lo
        part[f"inner_{jdir}"] = enclose_integral(mis_m * om_m, None, misp_c * om_c + mis_c * omp_c, h)
        part[f"om_sup_{jdir}"] = float(np.max(om_c.abs_sup()))
    return part


def _chunk_task(args):
    return chunk_enclosures(*args)


def validated_chunked(Ws, bs, c, cells, chunk=2000, workers=1):
    """Validated enclosures on `cells` uniform cells, evaluated in chunks of cells
    (bounded memory).  Returns, per integral, (midpoint sum, remainder, upper
    bound) -- for the inner products the enclosing interval -- and the sup bounds."""
    edges = np.linspace(0.0, 1.0, cells + 1)
    tasks = []
    for s in range(0, cells, chunk):
        e = edges[s:min(s + chunk, cells) + 1]
        tasks.append((Ws, bs, c, e[:-1], e[1:]))
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            parts = pool.map(_chunk_task, tasks, chunksize=1)
    else:
        parts = map(_chunk_task, tasks)
    acc = None
    for part in parts:                        # accumulate in chunk order
        if acc is None:
            acc = part
        else:
            for k, v in part.items():
                acc[k] = max(acc[k], v) if k.endswith("sup") or "_sup_" in k else (acc[k][0] + v[0], acc[k][1] + v[1])
    res = {}
    for k, v in acc.items():
        if isinstance(v, tuple):
            Qs, R = v
            res[k] = (Qs - R, Qs + R) if k.startswith("inner") else (Qs, R, Qs + R)
        else:
            res[k] = v
    return res


def assemble_case3(res, c, alpha, obj_w=0.5):
    """C3 majorants and assembly from the validated enclosures (upper bounds)."""
    p = len(c)
    nr = math.sqrt(res["rho2"][2])
    muS = CF_1D ** 2 * nr
    einf = CINF * CF_1D * nr
    Mv = 2 * res["v_sup"] + einf
    um = math.sqrt(res["mis2"][2])
    um_lo = math.sqrt(max(res["mis2"][0] - res["mis2"][1], 0.0))
    eg = np.empty(p); g_lo = np.empty(p); g_hi = np.empty(p)
    for j in range(p):
        nrv = math.sqrt(res[f"rhoj2_{j}"][2])
        muV = CF_1D ** 2 * (nrv + 3 * Mv * res[f"om_sup_{j}"] * muS)
        nw = math.sqrt(res[f"om2_{j}"][2])
        eg[j] = 2 * obj_w * (muS * nw + (um + muS) * muV)
        g_lo[j] = 2 * obj_w * res[f"inner_{j}"][0] + alpha * c[j]
        g_hi[j] = 2 * obj_w * res[f"inner_{j}"][1] + alpha * c[j]
    eta_g = float(np.sqrt(np.sum(eg ** 2)))
    chi_hi = float(np.sqrt(np.sum(np.maximum(np.abs(g_lo), np.abs(g_hi)) ** 2)))   # unconstrained: chi = |g|
    return dict(mu_S=muS, eta_g=eta_g, chi_theta_upper=chi_hi, bound_upper=chi_hi + eta_g,
                terminal_passes=bool(chi_hi + eta_g <= TOL), um=um, um_lo=um_lo)


# ------------------------------------------------------------- self test
def selftest():
    """Random tanh network: point jets against finite differences, cell
    enclosures against dense point samples, validated bound against a fine
    reference integral."""
    rng = np.random.default_rng(3)
    p, width, depth = 4, 16, 3
    Ws = [rng.standard_normal((width, 1 + p)) * 0.8]; bs = [rng.standard_normal(width) * 0.3]
    for _ in range(depth - 1):
        Ws.append(rng.standard_normal((width, width)) / math.sqrt(width)); bs.append(rng.standard_normal(width) * 0.3)
    Ws.append(rng.standard_normal((1, width)) / math.sqrt(width)); bs.append(rng.standard_normal(1) * 0.1)
    c = rng.uniform(-1, 1, p)
    # 1. point jets vs finite differences of rho, in x and in c_1
    xs = np.linspace(0.1, 0.9, 7)
    v_m, rho_m = residual_jets(Ws, bs, I(xs), c, 1)
    e = 1e-4
    _, rp = residual_jets(Ws, bs, I(xs + e), c, 1)
    _, rm = residual_jets(Ws, bs, I(xs - e), c, 1)
    fd1 = (rp.dx(0).lo - rm.dx(0).lo) / (2 * e)
    err1 = np.max(np.abs(fd1 - rho_m.dx(1).lo) / (np.abs(rho_m.dx(1).lo) + 1e-6))
    c2 = c.copy(); c2[1] += e; c3 = c.copy(); c3[1] -= e
    _, rc2 = residual_jets(Ws, bs, I(xs), c2, 1)
    _, rc3 = residual_jets(Ws, bs, I(xs), c3, 1)
    fde = (rc2.dx(0).lo - rc3.dx(0).lo) / (2 * e)
    erre = np.max(np.abs(fde - rho_m.dx(0, 1).lo) / (np.abs(rho_m.dx(0, 1).lo) + 1e-6))
    print(f"selftest: jet rho' vs FD rel err {err1:.2e}; jet d rho/dc_1 vs FD rel err {erre:.2e}")
    assert err1 < 1e-6 and erre < 1e-6
    # 2. cell enclosures contain dense point samples
    cells = 200
    edges = np.linspace(0, 1, cells + 1); lo, hi = edges[:-1], edges[1:]
    _, rho_c = residual_jets(Ws, bs, I(lo, hi), c, 1)
    worst = 0.0
    for q in np.linspace(0.02, 0.98, 25):
        xq = lo + q * (hi - lo)
        _, rq = residual_jets(Ws, bs, I(xq), c, 1)
        for k, e_ in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            val = rq.dx(k, e_).lo; enc = rho_c.dx(k, e_)
            assert np.all(val >= enc.lo - 1e-12) and np.all(val <= enc.hi + 1e-12), (k, e_)
            worst = max(worst, float(np.max(enc.hi - enc.lo) / (np.max(np.abs(val)) + 1e-300)))
    print(f"selftest: all dense samples inside the cell enclosures (200 cells); "
          f"worst enclosure width relative to the sup of the quantity {worst:.2e}")
    # 3. validated upper bound of ||rho||^2 above a fine reference integral
    res = validated_chunked(Ws, bs, c, 2000)
    Q, R, U = res["rho2"]
    xf = np.linspace(0, 1, 200001)
    _, rf = residual_jets(Ws, bs, I(xf), c, 0)
    ref = float(np.trapezoid(rf.dx(0).lo ** 2, xf))
    print(f"selftest: ||rho||^2 reference {ref:.6e}, midpoint {Q:.6e}, validated upper {U:.6e} "
          f"(inflation {U / ref - 1:.2e}); upper >= ref: {U >= ref}")
    assert U >= ref and abs(Q - ref) / ref < 1e-4
    print("selftest OK")


def rel_to_root(path):
    """Path relative to the supplement root, with '/' separators."""
    return os.path.relpath(os.path.abspath(path), ROOT).replace(os.sep, "/")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(ROOT, "data"), help="data folder of the supplement")
    ap.add_argument("--run", default=None,
                    help="C3 run folder with summary.json and the checkpoint "
                         "(default <data>/campaign/sa_cpitr/case3_semilinear1d)")
    ap.add_argument("--checkpoint", default="model_final.pt")
    ap.add_argument("--cells", type=int, nargs="+", default=[10000, 20000, 40000, 80000])
    ap.add_argument("--chunk", type=int, default=2000, help="cells per chunk (memory)")
    ap.add_argument("--workers", type=int, default=1, help="processes for the chunks of each cell count")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "checks"), help="output folder")
    ap.add_argument("--selftest", action="store_true", help="check the interval jets on a random network and exit")
    A = ap.parse_args(argv)
    if A.selftest:
        selftest()
        return
    run = A.run or os.path.join(A.data, "campaign", "sa_cpitr", "case3_semilinear1d")
    S = json.load(open(os.path.join(run, "summary.json")))
    assert S["case"] == "case3_semilinear1d", "implemented for C3 only"
    c = np.array(S["c_final"], float)
    alpha, n_cert = float(S["args"]["alpha"]), int(S["args"]["n_cert"])
    Ws, bs = weights_from_pt(os.path.join(run, A.checkpoint))
    print(f"network {[W.shape for W in Ws]}; c_final {c.tolist()}; alpha {alpha}; n_cert {n_cert}")

    G = grid_certificate(Ws, bs, c, alpha, n_cert)
    logged = dict(chi=S["chi_final"], eta_g=S["eta_g_final"], bound=S["returned_bound"])
    ok = abs(G["chi"] - logged["chi"]) <= 1e-8 * logged["chi"] and abs(G["eta_g"] - logged["eta_g"]) <= 1e-8 * logged["eta_g"]
    print(f"grid reproduction: chi {G['chi']:.10e} (log {logged['chi']:.10e}), eta_g {G['eta_g']:.10e} "
          f"(log {logged['eta_g']:.10e}) -> {'OK' if ok else 'MISMATCH'}")
    if not ok:
        sys.exit("the network read from the checkpoint does not reproduce the logged certificate; stopped")

    N, V = global_bound_weightnorm(Ws, bs)
    r0, r1, r2, g2 = global_bound_case3(V, c)
    E = (1.0 / n_cert) ** 2 / 24.0 * g2
    print(f"(A) global bound ||(rho^2)''|| <= {g2:.3e}; midpoint-rule remainder on the h = 1/{n_cert} grid: {E:.3e} "
          f"(against ||rho||^2 = {G['res'] ** 2:.3e})")

    rec = dict(run=rel_to_root(run), checkpoint=A.checkpoint, c_final=c.tolist(), alpha=alpha, n_cert=n_cert,
               grid=G, logged=logged, grid_reproduced=ok,
               global_bound=dict(N_sup=N, V_sup=V, rho=[r0, r1, r2], rho2_dd=g2, E_campaign_grid=E), validated={})
    for cells in A.cells:
        t = time.time()
        res = validated_chunked(Ws, bs, c, cells, A.chunk, A.workers)
        asm = assemble_case3(res, c, alpha)
        q, R, U = res["rho2"]
        print(f"(B) {cells} cells ({time.time() - t:.0f} s): ||rho||^2 in [{q:.4e}, {U:.4e}] (remainder {R / q:.1%}); "
              f"eta_g <= {asm['eta_g']:.4e} (grid {G['eta_g']:.4e}); chi_theta <= {asm['chi_theta_upper']:.4e} "
              f"(grid {G['chi']:.4e}); terminal bound <= {asm['bound_upper']:.4e} (grid {logged['bound']:.4e}); "
              f"passes tol: {asm['terminal_passes']}", flush=True)
        rec["validated"][str(cells)] = dict(enclosures={k: v for k, v in res.items()}, assembled=asm, seconds=time.time() - t)
    os.makedirs(A.out, exist_ok=True)
    path = os.path.join(A.out, "network_quad_bound_case3.json")
    json.dump(rec, open(path, "w"), indent=1, default=float)
    print("wrote", path)


if __name__ == "__main__":
    main()

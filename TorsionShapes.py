"""
TorsionShapes.py -- fast, exact tree-level bispectrum shapes of the three-field theory with torsion.

Quadratic theory (sound speed 1, units H = 1), exactly as in the paper:

    a^-3 L2 = 1/2 pidot_c^2 + 1/2 sdot_a^2 - (gradients) - 1/2 m2_ab s_a s_b
              + lam * pidot_c * s_1 + T * (sdot_1 s_2 - sdot_2 s_1),

with five parameters (m2_11, m2_22, m2_12, lam, T). The quadratic mixing lam and the torsion T are treated
exactly (non-perturbatively). Cubic interaction:  a^-3 L3 = -g O,  with O one of

    ('pd','pd','pd')            pidot_c^3                       (no exchange)
    ('pd','pd','s1'|'s2')       pidot_c^2 sigma_j               (single exchange)
    ('grad','s1'|'s2')          a^-2 (d_i pi_c)^2 sigma_j       (single exchange, gradient coupling)
    ('pd','sj','sk')            pidot_c sigma_j sigma_k         (double exchange)
    ('sj','sk','sl')            sigma_j sigma_k sigma_l         (triple exchange)

Output: the reduced shape  Shat = 2 pi Delta_zeta S / g,  where  <zeta zeta zeta>' = (2pi)^4 Delta_zeta^4 S/(k1k2k3)^2
and Delta_zeta^2 is the exact (amplified) power spectrum.

-----------------------------------------------------------------------------------------------------------------
Method
-----------------------------------------------------------------------------------------------------------------
Level 0 (once per parameter point, ~0.5 s). The three Bunch-Davies kernels (rotating +, rotating -, zero mode) are
built from the two convergent series of App. A (Frobenius series at s = 1 in w = (s-1)/(s+1), four power-law
series at s = infinity, joined at s0). This gives the late-time amplitudes pi_alpha(0), the spectrum R and the
connection coefficients C_b.

Level 1 (once per parameter point, ~0.1 s). After the Wick rotation tau = i u, every bulk-to-boundary propagator,
summed over the three channels, is a Laplace transform along the real s axis,

    G_sj(y)  = y^2 L[phi_j](y),                      phi_j = -(1/lam) sum_alpha pi_alpha(0) conj(N_alpha Psi_alpha,j)
    G_pd(y)  = y^2 ( L[s^2 phi_f](y) + e_pw e^-y ),    phi_f = sum_alpha pi_alpha(0) conj(N_alpha f_alpha),  f = h/(s^2-1)
    G_pi(y)  = L[phi_f](y) + y L[s phi_f](y) + e_pw (1+y) e^-y,

with y = k u and L[phi](y) = FP int_1^oo ds e^{-s y} phi(s). The channel sum is done once, at the level of the
spectral functions phi. Each L[phi] is tabulated on a fine logarithmic grid for y >= y_s; for y < y_s it is given
by its exact convergent expansion (four non-analytic towers y^{3/2+kappa_b+2n}, plus an entire function), built
from the series at infinity and from moments of phi on [1, s0].

Level 2 (per triangle, vectorised). With the Schwinger variable xi = k_T u and e_i = k_i/k_T,

    Shat = Re sum_perms int_0^oo dxi xi^-4 prod_l G_l(e_l xi) / (4 e1 e2 e3 R^{3/2})
           (gradient vertex: measure xi^-2 and the factor (e_c^2 - e_a^2 - e_b^2)/2).

The xi integral uses Gauss-Legendre panels in log xi on [xi_c, xi_max]. Below xi_c the integrand is a finite sum of
powers, integrated in closed form by analytic continuation. This "infrared continuation" equals the real-time in-in
result (Cauchy) and makes the Wick rotation valid for light fields too (all |Re kappa_b| < 3/2).

Squeezed limit (k1 = k2 = k_S, k3 = k_L = r k_S): the soft leg is replaced by its towers, and

    Shat_NA(r) = Re sum_b sum_n  Ccoef_{b,n} r^{1/2 + kappa_b + 2n},

with Ccoef = (soft factor) x (hard Mellin integral)/(2 R^{3/2}); see squeezed().

-----------------------------------------------------------------------------------------------------------------
Public functions
-----------------------------------------------------------------------------------------------------------------
    build_kernel_table(m2_11, m2_22, m2_12, lam, T, cache_dir=None)      Levels 0 and 1 (~0.6 s)
    shape(vertex, k1, k2, k3, table)                                      Level 2, vectorised over triangles
    shape_pidot3, shape_single, shape_single_grad, shape_double, shape_triple   (named wrappers)
    propagator(table, name, y)                                            Euclidean propagators 'pd','pi','s1','s2'
    squeezed(vertex, table, n_desc=2, m_analytic=-1)                      quasi-normal-mode expansion (Eq. squeezed)
    squeezed_eval(r, sq), clocks(sq)                                      evaluate / read off amplitudes and phases
    weak_mixing_soft(T, m2)                                               helicity soft factors at O(lam), Gamma fns
    weak_single_exchange(T, m2, theta, kind), weak_clocks(...)            single exchange at O(lam), any T
    weak_hard_double(T, m2, c, theta), weak_double_exchange(...)          double exchange at O(lam^2) (3F2 at 1)
    twofield_soft(lam, m2, eps)                                           exact soft factor at T = m12 = 0
    make_triangle_grid, template, cosine, scan_cosine_grid                as in FastShapes.py

Example
-------
    import numpy as np, TorsionShapes as TS
    tab = TS.build_kernel_table(6.0, 3.0, 1.0, lam=1.0, T=1.0)           # (m2_11, m2_22, m2_12, lam, T)
    k1, k2, k3 = TS.make_triangle_grid(60, 60, 1e-3)                      # 3600 triangles, k3 = 1
    S = TS.shape(('pd', 'pd', 's1'), k1, k2, k3, tab)                     # pidot_c^2 sigma_1, ~0.3 s
    sq = TS.squeezed(('pd', 'pd', 's1'), tab, n_desc=2, m_analytic=5)     # QNM expansion of the isosceles slice
    TS.clocks(sq)                                                          # [{omega, decay, A, phi}, ...]
    TS.weak_clocks(T=3.0, m2=6.0)                                          # closed form, isotropic, O(lam)

Validity: all late-time exponents |Re kappa_b| < 3/2, non-resonant (generic masses: no kappa_b - kappa_c in 2Z,
no kappa_b in 1/2 + Z). Double precision limits the total turning rate to Lambda = sqrt(lam^2 + 4 T^2) <~ 15
(about pi Lambda/(4 ln 10) digits are lost).
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import mpmath as mp
from scipy.special import gamma as _Gamma

TRIBONACCI = 1.8392867552141612


# ================================================================================================================
# 0. The kernel system and its two series (App. A)
# ================================================================================================================

class _KernelSystem:
    def __init__(self, m2_11, m2_22, m2_12, lam, T):
        self.m11, self.m22, self.m12 = (mp.mpf(float(x)) for x in (m2_11, m2_22, m2_12))
        self.lam, self.T = mp.mpf(float(lam)), mp.mpf(float(T))
        self.Lam = mp.sqrt(self.lam ** 2 + 4 * self.T ** 2)
        self.I = mp.eye(2)
        self.P1 = mp.matrix([[1, 0], [0, 0]])
        self.Jm = mp.matrix([[0, -1], [1, 0]])
        self.K = mp.matrix([[self.m11 + self.lam ** 2 - 2, self.m12], [self.m12, self.m22 - 2]])
        self.M = self.K - self.lam ** 2 * self.P1

    def R(self, v):          # recurrence at s = 1, Eq. (A5)
        l2, T, I, P1, Jm = self.lam ** 2, self.T, self.I, self.P1, self.Jm
        return (v ** 2 * I + l2 / 4 * P1 - T * v * Jm,
                -2 * (v - 1) ** 2 * I - l2 / 2 * P1 + self.K - T * Jm,
                (v - 2) ** 2 * I + l2 / 4 * P1 + T * (v - 2) * Jm)

    def Q(self, a):          # recurrence at s = infinity, Eq. (A9)
        return (a * (1 - a) * self.I - self.K + self.T * (1 - 2 * a) * self.Jm,
                2 * a ** 2 * self.I + self.M - self.T * (1 - 2 * a) * self.Jm,
                -a * (a + 1) * self.I)

    def kappas(self):
        A = self.m11 + self.lam ** 2 - mp.mpf(9) / 4
        D = self.m22 - mp.mpf(9) / 4
        B = A + D + 4 * self.T ** 2
        C = A * D - self.m12 ** 2
        disc = mp.sqrt(mp.mpc(B ** 2 - 4 * C))
        k1, k2 = mp.sqrt((-B + disc) / 2), mp.sqrt((-B - disc) / 2)
        return [k1, -k1, k2, -k2]


def _null_vector(A):
    v1 = mp.matrix([A[1, 1], -A[1, 0]])
    v2 = mp.matrix([A[0, 1], -A[0, 0]])
    v = v1 if mp.norm(v1) > mp.norm(v2) else v2
    return v / mp.norm(v)


def _series_one(ks, p, c0, n):
    """Coefficients c_0..c_n of Psi = sum c_n w^(n+p) (vectors (h, g))."""
    cs = [mp.matrix(c0)]
    zero = mp.matrix([0, 0])
    for k in range(1, n + 1):
        R0, R1, R2 = ks.R(k + p)
        prev2 = cs[k - 2] if k >= 2 else zero
        cs.append(mp.lu_solve(R0, -(R1 * cs[k - 1] + R2 * prev2)))
    return cs


def _series_inf(ks, kappa, n):
    """Coefficients e_0..e_n of Phi = sum e_k s^-(1/2+kappa+2k)."""
    a0 = mp.mpf(1) / 2 + kappa
    es = [_null_vector(ks.Q(a0)[0])]
    zero = mp.matrix([0, 0])
    for k in range(1, n + 1):
        a = a0 + 2 * k
        Q0 = ks.Q(a)[0]
        if abs(mp.det(Q0)) < mp.mpf(10) ** (-mp.mp.dps // 2) * (1 + abs(a)) ** 4:
            raise ValueError('resonant exponents at infinity (kappa_b - kappa_c even integer); perturb the masses')
        prev2 = es[k - 2] if k >= 2 else zero
        es.append(mp.lu_solve(Q0, -(ks.Q(a - 2)[1] * es[k - 1] + ks.Q(a - 4)[2] * prev2)))
    return es


def _connect(ks, cs, p, kap, es_all, s0):
    """Connection coefficients C_b (Psi = sum_b C_b Phi_b), by matching Psi and Psi' at s0, Eq. (A11)."""
    w0 = (s0 - 1) / (s0 + 1)
    Psi = mp.matrix([0, 0]); dPsi = mp.matrix([0, 0])
    for n, c in enumerate(cs):
        Psi += c * w0 ** (n + p)
        dPsi += c * (n + p) * w0 ** (n + p - 1)
    dPsi = dPsi * 2 / (s0 + 1) ** 2
    A = mp.matrix(4, 4)
    for b, (kappa, es) in enumerate(zip(kap, es_all)):
        Phi = mp.matrix([0, 0]); dPhi = mp.matrix([0, 0])
        for k, e in enumerate(es):
            a = mp.mpf(1) / 2 + kappa + 2 * k
            Phi += e * s0 ** (-a)
            dPhi += -a * e * s0 ** (-a - 1)
        A[0, b], A[1, b], A[2, b], A[3, b] = Phi[0], Phi[1], dPhi[0], dPhi[1]
    return mp.lu_solve(A, mp.matrix([Psi[0], Psi[1], dPsi[0], dPsi[1]]))


def _late_integral(cs, p, C, kap, es_all, s0):
    """FP int_1^oo h/(s^2-1) ds, Eqs. (A14)-(A16)."""
    w0 = (s0 - 1) / (s0 + 1)
    out = mp.mpc(0)
    for n, c in enumerate(cs):
        if n + p != 0:
            out += c[0] * w0 ** (n + p) / (2 * (n + p))
    for Cb, kappa, es in zip(C, kap, es_all):
        F = 0
        for k, e in enumerate(es):
            a = mp.mpf(1) / 2 + kappa + 2 * k
            F += e[0]
            out += Cb * F * s0 ** (-a - 1) / (a + 1)
    return out


def _level0(m2_11, m2_22, m2_12, lam, T, n_one=70, n_inf=70, s0=TRIBONACCI):
    lam, T = float(lam), float(T)
    if lam <= 0:
        raise ValueError('lam must be > 0 (at lam = 0 the Goldstone boson decouples and the bispectrum is trivial)')
    Lam = math.hypot(lam, 2 * T)
    dps = int(30 + 0.8 * Lam)
    with mp.workdps(dps):
        ks = _KernelSystem(m2_11, m2_22, m2_12, lam, T)
        kap = ks.kappas()
        if max(abs(mp.re(k)) for k in kap) >= 1.5:
            raise ValueError('a late-time exponent has |Re kappa| >= 3/2 (too light a field)')
        if min(abs(k) for k in kap) < 1e-8 or abs(kap[0] - kap[2]) < 1e-8:
            raise ValueError('degenerate late-time exponents; perturb the masses')
        for k in kap:
            if abs(mp.im(k)) < 1e-8 and abs(mp.re(k) - mp.nint(mp.re(k) - 0.5) - 0.5) < 1e-6:
                raise ValueError('late-time exponent kappa in 1/2 + Z: the propagators carry logarithms; perturb the masses')
        s0m = mp.mpf(s0)
        es_all = [_series_inf(ks, k, n_inf) for k in kap]
        p = 1j * ks.Lam / 2
        T_mp = ks.T
        c_rot = _series_one(ks, p, [2 ** p, 2 ** p * T_mp / p], n_one)
        C_rot = _connect(ks, c_rot, p, kap, es_all, s0m)
        J = _late_integral(c_rot, p, C_rot, kap, es_all, s0m)
        c_zero = _series_one(ks, mp.mpf(0), [0, 1], n_one)
        C_zero = _connect(ks, c_zero, mp.mpf(0), kap, es_all, s0m)
        I0 = mp.re(_late_integral(c_zero, mp.mpf(0), C_zero, kap, es_all, s0m))
        Lm = ks.Lam
        N_p = ks.lam * mp.exp(-1j * mp.pi * (1 + p) / 2) / (mp.sqrt(2) * mp.gamma(1 + p))
        N_m = ks.lam * mp.exp(-1j * mp.pi * (1 - p) / 2) / (mp.sqrt(2) * mp.gamma(1 - p))
        N_0 = -1j * ks.lam ** 2 / Lm
        E_0 = 2j * T_mp / Lm
        pi0 = [N_p * J, N_m * mp.conj(J), 1j * (2 * T_mp - ks.lam ** 2 * I0) / Lm]
        R = sum(abs(x) ** 2 for x in pi0)
        cvt = lambda lst: np.array([[complex(v[0]), complex(v[1])] for v in lst])
        return dict(lam=lam, T=T, Lam=Lam, m2=(float(m2_11), float(m2_22), float(m2_12)), s0=s0,
                    kappa=np.array([complex(k) for k in kap]),
                    e_inf=[cvt(es) for es in es_all],
                    p_rot=complex(p), c_rot=cvt(c_rot), C_rot=np.array([complex(c) for c in C_rot]),
                    c_zero=cvt(c_zero), C_zero=np.array([complex(c) for c in C_zero]),
                    J=complex(J), I0=float(I0),
                    N=np.array([complex(N_p), complex(N_m), complex(N_0)]),
                    E0=complex(E_0),
                    pi0=np.array([complex(x) for x in pi0]), R=float(R))


# ================================================================================================================
# 1. Level 1: spectral functions, their Laplace transforms and small-y expansions
# ================================================================================================================

def _gl_panels(edges, n):
    x, w = np.polynomial.legendre.leggauss(n)
    a, b = np.asarray(edges[:-1]), np.asarray(edges[1:])
    nodes = (0.5 * (b - a)[:, None] * x[None, :] + 0.5 * (a + b)[:, None]).ravel()
    weights = (0.5 * (b - a)[:, None] * w[None, :]).ravel()
    return nodes, weights


def _kernels_on(d, s, w=None):
    """Psi_rot(s), Psi_zero(s) (shape (len(s), 2)) on s > 1, from the series at 1 (s <= s0) or at infinity.
       Pass w = (s-1)/(s+1) when it is known more accurately than s (nodes very close to s = 1)."""
    s = np.asarray(s, float)
    out = {}
    lo = s <= d['s0']
    w = (s - 1) / (s + 1) if w is None else np.asarray(w, float)
    for name, c, p, C in (('rot', d['c_rot'], d['p_rot'], d['C_rot']), ('zero', d['c_zero'], 0.0, d['C_zero'])):
        val = np.zeros((len(s), 2), complex)
        if lo.any():
            wl = w[lo]
            n = np.arange(len(c))
            P = wl[:, None] ** n[None, :]
            val[lo] = (P @ c) * (wl ** p)[:, None]
        if (~lo).any():
            sh = s[~lo]
            acc = np.zeros((len(sh), 2), complex)
            for Cb, kappa, es in zip(C, d['kappa'], d['e_inf']):
                a = 0.5 + kappa + 2 * np.arange(len(es))
                acc += Cb * (np.exp(-np.outer(np.log(sh), a)) @ es)
            val[~lo] = acc
        out[name] = val
    return out


class _Spectral:
    """A spectral function phi(s) on s > 1 (channel sum done), with what is needed for its Laplace transforms:
       towers  phi ~ sum_i d_i s^-beta_i  (s -> oo),  moments  M_m = FP int_1^s0 s^m phi ds,  and node values."""

    def __init__(self, beta, dcoef, moments, nodes_val, head):
        self.beta, self.d, self.M = np.asarray(beta), np.asarray(dcoef), np.asarray(moments)
        self.vals, self.head = nodes_val, head


def _level1_spectral(d, n_tower=40, m_max=24, wmin=1e-15, w_panel=0.75, n_gl=16, ys=0.1):
    lam = d['lam']
    pi0, N = d['pi0'], d['N']
    wt = pi0 * np.conj(N)          # pi_alpha(0) conj(N_alpha):  (+, -, 0)
    s0 = d['s0']
    w0 = (s0 - 1) / (s0 + 1)
    # nodes on [1, s0] in t = ln w
    edges = np.arange(np.log(wmin), np.log(w0), w_panel)
    edges = np.append(edges, np.log(w0))
    t1, wt1 = _gl_panels(edges, n_gl)
    w1 = np.exp(t1)
    s1 = (1 + w1) / (1 - w1)
    ds1 = wt1 * 2 * w1 / (1 - w1) ** 2          # ds = 2 w dt/(1-w)^2
    # nodes on [s0, smax] in ln s
    smax = 1 + 45.0 / ys
    edges2 = np.linspace(np.log(s0), np.log(smax), int(np.ceil((np.log(smax) - np.log(s0)) / 0.25)) + 1)
    t2, wt2 = _gl_panels(edges2, n_gl)
    s2 = np.exp(t2)
    ds2 = wt2 * s2
    s_all = np.concatenate([s1, s2]); ds_all = np.concatenate([ds1, ds2]); inner = np.arange(len(s1))
    sm1 = np.concatenate([2 * w1 / (1 - w1), s2 - 1])          # s - 1, accurate near s = 1
    K = _kernels_on(d, s_all, w=np.concatenate([w1, (s2 - 1) / (s2 + 1)]))
    hr, gr = K['rot'][:, 0], K['rot'][:, 1]
    hz, gz = K['zero'][:, 0].real, K['zero'][:, 1].real
    # spectral functions (conj of the + channel kernel = the - channel kernel on s > 1)
    phi1 = -(wt[0] * np.conj(hr) + wt[1] * hr + wt[2] * hz) / lam
    phi2 = -(wt[0] * np.conj(gr) + wt[1] * gr + wt[2] * gz) / lam
    phif = (wt[0] * np.conj(hr) + wt[1] * hr + wt[2] * hz) / (sm1 * (sm1 + 2))
    # heads (w < wmin): only phi_f needs one, from the rotating channels ~ (c0)_h w^(p-1)/2 in w
    p = d['p_rot']; c0h = d['c_rot'][0, 0]
    head_f = 0.5 * (wt[0] * np.conj(c0h) * wmin ** np.conj(p) / np.conj(p) + wt[1] * c0h * wmin ** p / p)
    # towers at infinity
    kap, es_all = d['kappa'], d['e_inf']
    b1, d1, b2, d2, bf, df = [], [], [], [], [], []
    for b in range(4):
        es = es_all[b][:n_tower]
        a = 0.5 + kap[b] + 2 * np.arange(len(es))
        Fh_r = np.cumsum(es[:, 0])
        cr, cz = d['C_rot'][b], d['C_zero'][b]
        # direct (- channel uses Psi_rot unconjugated, zero mode real)
        co = wt[1] * cr + wt[2] * cz
        b1 += list(a); d1 += list(-co * es[:, 0] / lam)
        b2 += list(a); d2 += list(-co * es[:, 1] / lam)
        bf += list(a + 2); df += list(co * Fh_r)
        # conjugated (+ channel)
        ac = np.conj(a)
        b1 += list(ac); d1 += list(-wt[0] * np.conj(cr * es[:, 0]) / lam)
        b2 += list(ac); d2 += list(-wt[0] * np.conj(cr * es[:, 1]) / lam)
        bf += list(ac + 2); df += list(wt[0] * np.conj(cr * Fh_r))
    # moments FP int_1^s0 s^m phi ds  (m up to m_max + 2)
    mm = np.arange(m_max + 3)
    S1pow = s1[:, None] ** mm[None, :]
    out = {}
    for name, phi, beta, dco, head in (('s1', phi1, b1, d1, 0.0), ('s2', phi2, b2, d2, 0.0),
                                        ('f', phif, bf, df, head_f)):
        M = (ds1 * phi[inner]) @ S1pow + head
        out[name] = _Spectral(beta, dco, M, phi, head)
    return out, s_all, ds_all, sm1


class _Leg:
    """One channel-summed Euclidean propagator G(y) = e^-y F(y).
       F is tabulated on a uniform grid in ln y over [y_min, y_max]: from Laplace quadrature for y >= ys and from
       the exact convergent expansion  G(y) = sum_i c_i y^E_i  for y < ys. Evaluation: piecewise-cubic Lagrange
       interpolation in ln y (one gather of four coefficients and a Horner step per point)."""

    def __init__(self, E, c, ly0, h, F, ys, ly_min=np.log(1e-11)):
        self.E, self.c = np.asarray(E, complex), np.asarray(c, complex)
        self.ys, self.h = ys, h
        # drop series terms that are negligible on y < ys
        big = np.abs(self.c) * ys ** self.E.real
        keep = big > 1e-18 * big.max()
        self.E, self.c = self.E[keep], self.c[keep]
        # extend the table down to y_min with the series
        n_low = int(np.ceil((ly0 - ly_min) / h))
        ly_low = ly0 - h * np.arange(n_low, 0, -1)
        y_low = np.exp(ly_low)
        F_low = self.series(y_low) * np.exp(y_low)
        self.ly0 = ly_low[0]
        Fall = np.concatenate([F_low, F])
        # cubic Lagrange (nodes i-1..i+2) as a polynomial in the fraction f in [0, 1)
        Fm, F0, F1, F2 = Fall[:-3], Fall[1:-2], Fall[2:-1], Fall[3:]
        self.A = np.stack([F0, -Fm / 3 - F0 / 2 + F1 - F2 / 6, Fm / 2 - F0 + F1 / 2,
                           -Fm / 6 + F0 / 2 - F1 / 2 + F2 / 6], axis=-1)
        self.lyA0 = self.ly0 + h                    # ln y of node F0 for row 0
        self.ymax = np.exp(self.lyA0 + h * (len(self.A) - 1))

    def series(self, y):
        y = np.asarray(y, float)
        return np.exp(np.log(y)[..., None] * self.E) @ self.c

    def F_at_logs(self, ly):
        """e^y G(y) at ln y = ly (any shape)."""
        x = (ly - self.lyA0) / self.h
        i = np.clip(np.floor(x).astype(np.int64), 0, len(self.A) - 1)
        f = x - i
        a = self.A[i]
        return ((a[..., 3] * f + a[..., 2]) * f + a[..., 1]) * f + a[..., 0]

    def __call__(self, y):
        y = np.asarray(y, float)
        out = np.empty(y.shape, complex)
        lo = y < np.exp(self.ly0 + 2 * self.h)
        if lo.any():
            out[lo] = self.series(y[lo])
        if (~lo).any():
            out[~lo] = self.F_at_logs(np.log(y[~lo])) * np.exp(-y[~lo])
        return out


def _tower_and_entire(spec, q, n_keep_tower, m_keep, s0):
    """Expansion of L[s^q phi](y) = sum d Gamma(1-beta+q) y^(beta-q-1) + sum_m (-y)^m/m! B_m."""
    beta = spec.beta - q
    E_t, c_t = [], []
    # non-analytic towers: keep the first n_keep_tower terms of each tower (they are ordered by k inside each b)
    nt = len(beta) // 8           # entries were appended per b in two blocks of equal length
    for blk in range(8):
        sl = slice(blk * nt, blk * nt + n_keep_tower)
        bb, dd = beta[sl], spec.d[sl]
        E_t += list(bb - 1); c_t += list(dd * _Gamma(1 - bb))
    B = np.array([spec.M[m + q] - np.sum(spec.d * s0 ** (m + 1 - beta) / (m + 1 - beta)) for m in range(m_keep + 1)])
    E_e = list(np.arange(m_keep + 1, dtype=float))
    c_e = list(B * (-1.0) ** np.arange(m_keep + 1) / np.array([math.factorial(m) for m in range(m_keep + 1)]))
    return np.array(E_t), np.array(c_t), np.array(E_e, complex), np.array(c_e)


def build_kernel_table(m2_11, m2_22, m2_12, lam, T, cache_dir=None, ys=0.1, ymax=40.0, h=0.004,
                       n_tower=8, m_keep=18):
    """
    Levels 0 and 1 for one parameter point: kernels from the series of App. A, late-time amplitudes, spectrum,
    and the four channel-summed Euclidean propagators 'pd' (pidot_c), 'pi' (pi_c), 's1', 's2'.
    Returns a dict ('table') used by all shape and squeezed-limit functions.
    """
    key = f"m11{float(m2_11):.6f}_m22{float(m2_22):.6f}_m12{float(m2_12):.6f}_lam{float(lam):.6f}_T{float(T):.6f}"
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"torsion_{key}.npz"
        if cache_path.exists():
            import pickle
            return pickle.loads(np.load(cache_path, allow_pickle=True)['tab'].item())
    d = _level0(m2_11, m2_22, m2_12, lam, T)
    spec, s_all, ds_all, sm1 = _level1_spectral(d, ys=ys)
    s0 = d['s0']
    # Laplace transforms on the grid y >= ys:  e^y L[s^q phi](y) = int ds e^{-(s-1)y} s^q phi
    ly = np.arange(np.log(ys) - 3 * h, np.log(ymax) + 3 * h, h)
    y = np.exp(ly)
    Emat = np.exp(-np.outer(y, sm1)) * ds_all[None, :]
    Lap = {}
    for name in ('s1', 's2'):
        Lap[name] = Emat @ spec[name].vals + spec[name].head
    for q in (0, 1, 2):
        Lap['f%d' % q] = Emat @ (s_all ** q * spec['f'].vals) + spec['f'].head
    e_pw = d['pi0'][2] * np.conj(d['E0'])
    F = {'s1': y ** 2 * Lap['s1'], 's2': y ** 2 * Lap['s2'],
         'pd': y ** 2 * (Lap['f2'] + e_pw),
         'pi': Lap['f0'] + y * Lap['f1'] + e_pw * (1 + y)}
    # small-y expansions
    ser = {}
    for name in ('s1', 's2'):
        Et, ct, Ee, ce = _tower_and_entire(spec[name], 0, n_tower, m_keep, s0)
        ser[name] = (np.concatenate([Et + 2, Ee + 2]), np.concatenate([ct, ce]))
    Et2, ct2, Ee2, ce2 = _tower_and_entire(spec['f'], 2, n_tower, m_keep, s0)
    fact = np.array([math.factorial(m) for m in range(m_keep + 1)], float)
    pw = e_pw * (-1.0) ** np.arange(m_keep + 1) / fact                     # e_pw e^-y
    ser['pd'] = (np.concatenate([Et2 + 2, Ee2 + 2, np.arange(m_keep + 1) + 2.0]), np.concatenate([ct2, ce2, pw]))
    Et0, ct0, Ee0, ce0 = _tower_and_entire(spec['f'], 0, n_tower, m_keep, s0)
    Et1, ct1, Ee1, ce1 = _tower_and_entire(spec['f'], 1, n_tower, m_keep, s0)
    pw1 = np.concatenate([pw, pw])                                          # e_pw (1+y) e^-y
    Epw1 = np.concatenate([np.arange(m_keep + 1), np.arange(m_keep + 1) + 1.0])
    ser['pi'] = (np.concatenate([Et0, Ee0, Et1 + 1, Ee1 + 1, Epw1]), np.concatenate([ct0, ce0, ct1, ce1, pw1]))
    legs = {name: _Leg(*ser[name], ly[0], h, F[name], ys) for name in ('s1', 's2', 'pd', 'pi')}
    tab = dict(d=d, legs=legs, R=d['R'], lam=d['lam'], T=d['T'], kappa=d['kappa'], ys=ys, spec=spec, e_pw=e_pw)
    if cache_dir is not None:
        import pickle
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, tab=np.array(pickle.dumps(tab), dtype=object))
    return tab


def propagator(table, name, y):
    """Channel-summed Euclidean propagator G_name(y), name in {'pd', 'pi', 's1', 's2'}."""
    return table['legs'][name](np.asarray(y, float))


# ================================================================================================================
# 2. Level 2: shapes
# ================================================================================================================

def _parse(vertex):
    v = tuple(vertex)
    if v[0] == 'grad':
        if len(v) != 2 or v[1] not in ('s1', 's2'):
            raise ValueError("gradient vertex is ('grad', 's1') or ('grad', 's2')")
        return ('pi', 'pi', v[1]), True
    if len(v) != 3 or any(l not in ('pd', 's1', 's2') for l in v):
        raise ValueError("vertex legs must be three of 'pd', 's1', 's2' (or ('grad', 'sj'))")
    return v, False


def _xi_grid(table, legs, xi_c, xi_max, n_gl):
    """Gauss-Legendre panels in ln xi; the panel width follows the fastest log-oscillation of the integrand."""
    om = 3 * max(abs(k.imag) for k in table['kappa']) + 1.0
    width = min(0.6, 8.0 / om)
    edges = np.linspace(np.log(xi_c), np.log(xi_max), int(np.ceil(np.log(xi_max / xi_c) / width)) + 1)
    t, w = _gl_panels(edges, n_gl)
    return np.exp(t), w


def _ir_terms(table, types, meas, yc, tol):
    """Small-xi part  int_0^xi_c dxi xi^-meas prod_l G_l(e_l xi)  in closed form (analytic continuation):
       sum_ijk c_i c_j c_k e1^E_i e2^E_j e3^E_k xi_c^(E-meas+1)/(E-meas+1),  E = E_i + E_j + E_k.
       Returns per-leg exponent lists and the dense weight tensor (pruned with the bound e_l xi_c <= yc)."""
    xi_c = 2 * yc
    lists = []
    for t in types:
        L = table['legs'][t]
        big = np.abs(L.c) * yc ** L.E.real
        keep = big > 1e-16 * big.max()
        lists.append((L.E[keep], L.c[keep]))
    (E1, c1), (E2, c2), (E3, c3) = lists
    Es = E1[:, None, None] + E2[None, :, None] + E3[None, None, :]
    Cs = c1[:, None, None] * c2[None, :, None] * c3[None, None, :]
    den = Es - meas + 1
    W = Cs * xi_c ** den / den
    bound = np.abs(Cs) * yc ** Es.real * xi_c ** (1.0 - meas) / np.abs(den)
    W[bound < tol] = 0
    i = np.nonzero(np.abs(W).sum((1, 2)))[0]; j = np.nonzero(np.abs(W).sum((0, 2)))[0]; k = np.nonzero(np.abs(W).sum((0, 1)))[0]
    return E1[i], E2[j], E3[k], W[np.ix_(i, j, k)]


def shape(vertex, k1, k2, k3, table, yc=1e-3, xi_max=60.0, n_gl=12, tol=1e-13):
    """
    Reduced shape Shat(k1, k2, k3) = 2 pi Delta_zeta S/g of the cubic vertex a^-3 L3 = -g O, vectorised over
    triangles. vertex: e.g. ('pd','pd','s1'), ('pd','s1','s2'), ('s1','s1','s2'), ('pd','pd','pd'), ('grad','s1').
    """
    legs, grad = _parse(vertex)
    k1, k2, k3 = np.broadcast_arrays(*(np.atleast_1d(np.asarray(k, float)) for k in (k1, k2, k3)))
    kT = k1 + k2 + k3
    e = np.stack([k1, k2, k3]) / kT
    le = np.log(e)
    meas = 2 if grad else 4
    xi_c = 2 * yc
    xi, wxi = _xi_grid(table, legs, xi_c, xi_max, n_gl)
    lxi = np.log(xi)
    base_w = wxi * xi ** (1 - meas) * np.exp(-xi)          # d ln xi Jacobian and prod_l e^{-e_l xi} = e^{-xi}
    vals = {}
    for t in set(legs):
        L = table['legs'][t]
        for a in range(3):
            vals[(t, a)] = L.F_at_logs(le[a][:, None] + lxi[None, :])
    ir_cache = {}
    total = np.zeros(len(k1), complex)
    for perm in itertools.permutations(range(3)):
        # leg l sits at momentum perm[l]
        prod = vals[(legs[0], perm[0])] * vals[(legs[1], perm[1])] * vals[(legs[2], perm[2])]
        num = prod @ base_w
        tkey = tuple(legs[perm.index(a)] for a in range(3))         # leg type at momenta 1, 2, 3
        if tkey not in ir_cache:
            E1, E2, E3, W = _ir_terms(table, tkey, meas, yc, tol)
            if W.size:
                A1 = np.exp(np.outer(le[0], E1)); A2 = np.exp(np.outer(le[1], E2)); A3 = np.exp(np.outer(le[2], E3))
                X = np.tensordot(A3, W, axes=([1], [2]))                    # (n, i, j), one BLAS call
                ir_cache[tkey] = np.einsum('ni,ni->n', A1, np.einsum('nij,nj->ni', X, A2))
            else:
                ir_cache[tkey] = 0.0
        contrib = num + ir_cache[tkey]
        if grad:
            ec, ea, eb = e[perm[2]], e[perm[0]], e[perm[1]]
            contrib = contrib * (ec ** 2 - ea ** 2 - eb ** 2) / 2
        total += contrib
    return total.real / (4 * e[0] * e[1] * e[2] * table['R'] ** 1.5)


def shape_pidot3(k1, k2, k3, table, **kw):
    return shape(('pd', 'pd', 'pd'), k1, k2, k3, table, **kw)


def shape_single(k1, k2, k3, table, j=1, **kw):
    return shape(('pd', 'pd', 's%d' % j), k1, k2, k3, table, **kw)


def shape_single_grad(k1, k2, k3, table, j=1, **kw):
    return shape(('grad', 's%d' % j), k1, k2, k3, table, **kw)


def shape_double(k1, k2, k3, table, j=1, k=2, **kw):
    return shape(('pd', 's%d' % j, 's%d' % k), k1, k2, k3, table, **kw)


def shape_triple(k1, k2, k3, table, j=1, k=1, l=1, **kw):
    return shape(('s%d' % j, 's%d' % k, 's%d' % l), k1, k2, k3, table, **kw)


# ================================================================================================================
# 3. Squeezed limit: all quasi-normal modes
# ================================================================================================================

def _soft_towers(table, name, n_desc, m_analytic=-1):
    """Late-time expansion of the soft leg G_name(y) = sum_i s_i y^E_i, split into the non-analytic towers
       E = 3/2 + kappa_b + 2n  (keys ('qnm', b, n), n <= n_desc) and the analytic part E integer (keys ('an', E),
       up to the shape exponent E - 1 <= m_analytic)."""
    L = table['legs'][name]
    kap = table['kappa']
    out = {}
    for E, c in zip(L.E, L.c):
        x = E - 1.5
        hit = None
        for b, k in enumerate(kap):
            n = (x - k) / 2
            if abs(n.imag) < 1e-9 and abs(n.real - round(n.real)) < 1e-9 and n.real > -0.5:
                hit = (b, int(round(n.real)))
                break
        if hit is not None:
            if hit[1] <= n_desc:
                out[('qnm',) + hit] = out.get(('qnm',) + hit, 0) + c
        elif abs(E.imag) < 1e-12 and abs(E.real - round(E.real)) < 1e-12 and E.real - 1 <= m_analytic + 1e-9:
            key = ('an', int(round(E.real)))
            out[key] = out.get(key, 0) + c
    return out


def _mellin(table, A, B, c, meas, yc=1e-3, vmax=60.0, n_gl=16, tol=1e-15):
    """H_AB(c) = int_0^oo dv v^(c-meas) G_A(v) G_B(v); IR part by analytic continuation of the exact series."""
    vc = yc
    om = 2 * max(abs(k.imag) for k in table['kappa']) + abs(np.imag(c)) + 1.0
    width = min(0.5, 8.0 / om)
    edges = np.linspace(np.log(vc), np.log(vmax), int(np.ceil(np.log(vmax / vc) / width)) + 1)
    t, w = _gl_panels(edges, n_gl)
    v = np.exp(t)
    GA, GB = table['legs'][A](v), table['legs'][B](v)
    LA, LB = table['legs'][A], table['legs'][B]
    out = []
    for cc in np.atleast_1d(c):
        num = np.sum(w * v ** (cc - meas + 1) * GA * GB)
        Ex = LA.E[:, None] + LB.E[None, :] + cc - meas + 1
        Cm = LA.c[:, None] * LB.c[None, :]
        ir = np.sum(Cm * vc ** Ex / Ex)
        out.append(num + ir)
    return np.array(out)


def squeezed(vertex, table, n_desc=2, m_analytic=-1):
    """
    Isosceles squeezed expansion, k1 = k2 = k_S, k3 = k_L = r k_S:

        Shat(r) = Re sum_b sum_n  coef_{b,n} r^{1/2 + kappa_b + 2n}   +   sum_m a_m r^m ,

    the four towers of quasi-normal modes (n = 0..n_desc) and, if m_analytic >= 1, the analytic part up to r^m_analytic.
    coef = (soft factor of the leg at k_L) x (hard Mellin integral of the two legs at k_S) / (2 R^{3/2}), summed over
    the legs that can be soft. Returns dict(expo, coef, b, n) with b = -1, n = m for analytic terms.
    """
    legs, grad = _parse(vertex)
    kap = table['kappa']
    acc = {}
    def add(key, val):
        acc[key] = acc.get(key, 0) + val / (2 * table['R'] ** 1.5)
    for i in range(3):
        soft = legs[i]
        hard = [legs[j] for j in range(3) if j != i]
        tw = _soft_towers(table, soft, n_desc, m_analytic)
        for key, sc in tw.items():
            if key[0] == 'qnm':
                b, n = key[1], key[2]
                c = 1.5 + kap[b] + 2 * n
                shift_key = lambda d: ("qnm", b, n + d // 2)
            else:
                c = complex(key[1])
                shift_key = lambda d, E=key[1]: ('an', E + d)
            if not grad:
                add(shift_key(0), sc * _mellin(table, hard[0], hard[1], c, 4)[0])
            else:
                H = _mellin(table, hard[0], hard[1], c, 2)[0]
                if soft in ('s1', 's2'):
                    add(shift_key(0), -sc * H)            # k1.k2 = -k_S^2 (1 - r^2/2)
                    add(shift_key(2), 0.5 * sc * H)
                else:
                    add(shift_key(2), -0.5 * sc * H)      # soft pi: k_L.k_S = -k_L^2/2
    keys = [k for k in acc if not (k[0] == 'an' and k[1] - 1 > m_analytic)]
    keys = sorted(keys, key=lambda k: (k[0] != 'qnm', k[-1], k[1] if k[0] == 'qnm' else 0))
    expo = np.array([0.5 + kap[k[1]] + 2 * k[2] if k[0] == 'qnm' else complex(k[1] - 1) for k in keys])
    return dict(expo=expo, coef=np.array([acc[k] for k in keys]),
                b=np.array([k[1] if k[0] == 'qnm' else -1 for k in keys]),
                n=np.array([k[2] if k[0] == 'qnm' else k[1] - 1 for k in keys]))


def squeezed_eval(r, sq, n_max=None, analytic=True):
    r = np.atleast_1d(np.asarray(r, float))
    m = np.ones(len(sq['expo']), bool) if n_max is None else ((sq['n'] <= n_max) | (sq['b'] < 0))
    if not analytic:
        m &= sq['b'] >= 0
    return np.real(np.exp(np.outer(np.log(r), sq['expo'][m])) @ sq['coef'][m])


def clocks(sq, n=0):
    """Pair the leading (n = 0) coefficients into log-oscillations:
       Shat_NA ⊃ A r^(1/2 + Re kappa) cos(omega ln r + phi),  omega = |Im kappa| > 0.
       Returns a list of dicts (omega, decay = 1/2 + Re kappa, A, phi), sorted by decay then omega."""
    m = (sq['n'] == n) & (sq['b'] >= 0)
    E, C = sq['expo'][m], sq['coef'][m]
    used, out = set(), []
    for i in range(len(E)):
        if i in used:
            continue
        j = int(np.argmin(np.abs(E - np.conj(E[i])) + 1e9 * (np.arange(len(E)) == i)))
        if abs(E[j] - np.conj(E[i])) > 1e-8 or abs(E[i].imag) < 1e-12:
            used.add(i)
            out.append(dict(omega=abs(E[i].imag), decay=E[i].real, A=abs(C[i]), phi=float(np.angle(C[i])) * np.sign(E[i].imag or 1)))
            continue
        used |= {i, j}
        ip, im_ = (i, j) if E[i].imag > 0 else (j, i)
        D = C[ip] + np.conj(C[im_])
        out.append(dict(omega=E[ip].imag, decay=E[ip].real, A=abs(D), phi=float(np.angle(D))))
    return sorted(out, key=lambda z: (round(z['decay'], 9), z['omega']))


# ================================================================================================================
# 4. Isotropic models at weak mixing, exact in torsion (closed forms)
# ================================================================================================================

def _cg(z):
    return complex(mp.gamma(mp.mpc(z)))


def weak_mixing_soft(T, m2):
    """
    Soft factors of the helicity propagators G_pm = G_s1 +- i G_s2 at O(lam), isotropic masses m2, torsion T > 0:

        G_+(y) ⊃ lam sum_eps Zp[eps] y^(3/2 - eps nu - i T),   G_-(y) ⊃ lam sum_eps Zm[eps] y^(3/2 - eps conj(nu) + i T),

    with nu = nu_T = sqrt(9/4 - m2 - T^2), and
        Zp[eps] = e^{-pi T/2} e^{+i pi (1 + 2 eps nu)/4} Q_eps,   Zm[eps] = conj( e^{+pi T/2} e^{-i pi (1 + 2 eps nu)/4} Q_eps ),
        Q_eps   = Gamma(eps nu) Gamma(1/2 + eps nu + i T) Gamma(3/4 - eps nu/2 + i T/2)
                  / [ 2 Gamma(1 + i T) Gamma(3/4 + eps nu/2 - i T/2) ].
    Returns dict(nu, Zp, Zm, kp, km) with exponents kappa (G ~ y^(3/2+kappa)).
    """
    with mp.workdps(30):
        nu = mp.sqrt(mp.mpc(2.25 - m2 - T ** 2))
        Zp, Zm, kp, km = {}, {}, {}, {}
        for eps in (1, -1):
            Q = (mp.gamma(eps * nu) * mp.gamma(0.5 + eps * nu + 1j * T) * mp.gamma(0.75 - eps * nu / 2 + 0.5j * T)
                 / (2 * mp.gamma(1 + 1j * T) * mp.gamma(0.75 + eps * nu / 2 - 0.5j * T)))
            ph = mp.pi * (1 + 2 * eps * nu) / 4
            Zp[eps] = complex(mp.exp(-mp.pi * T / 2) * mp.exp(1j * ph) * Q)
            Zm[eps] = complex(mp.conj(mp.exp(mp.pi * T / 2) * mp.exp(-1j * ph) * Q))
            kp[eps] = complex(-eps * nu - 1j * T)
            km[eps] = complex(-eps * mp.conj(nu) + 1j * T)
        return dict(nu=complex(nu), Zp=Zp, Zm=Zm, kp=kp, km=km)


def hard_free(c, kind):
    """Hard factors with two free Goldstone legs at k_S (Euclidean, H = 1), for a soft leg ~ y^c:
         'pd' : int dv v^(c-4) (v^2 e^-v)^2               = Gamma(c+1)/2^(c+1)          (pidot_c^2 sigma)
         'grad': -int dv v^(c-2) ((1+v) e^-v)^2           = -[Gamma(c-1)/2^(c-1) + Gamma(c)/2^(c-1) + Gamma(c+1)/2^(c+1)]
                 (a^-2 (d pi_c)^2 sigma, leading order in r, with k1.k2 -> -k_S^2)."""
    c = complex(c)
    if kind == 'pd':
        return _cg(c + 1) / 2 ** (c + 1)
    if kind == 'grad':
        return -(_cg(c - 1) / 2 ** (c - 1) + 2 * _cg(c) / 2 ** c + _cg(c + 1) / 2 ** (c + 1))
    raise ValueError(kind)


def weak_single_exchange(T, m2, theta=0.0, kind='pd'):
    """
    Leading-order (O(lam)) squeezed collider signal of the single-exchange vertex pidot_c^2 sigma_theta
    (kind='pd') or a^-2 (d pi_c)^2 sigma_theta (kind='grad'), sigma_theta = cos(theta) s1 + sin(theta) s2:

        Shat_NA / lam = (1/2) Re sum_eps e^{-i theta} cosh[pi T/2 - i pi(1+2 eps nu)/4] Q_eps H(3/2 - eps nu - iT)
                        x r^(1/2 - eps nu - iT)

    Returns dict(expo, coef) such that Shat_NA/lam = Re sum coef r^expo.
    """
    with mp.workdps(30):
        nu = mp.sqrt(mp.mpc(2.25 - m2 - T ** 2))
        expo, coef = [], []
        for eps in (1, -1):
            Q = (mp.gamma(eps * nu) * mp.gamma(0.5 + eps * nu + 1j * T) * mp.gamma(0.75 - eps * nu / 2 + 0.5j * T)
                 / (2 * mp.gamma(1 + 1j * T) * mp.gamma(0.75 + eps * nu / 2 - 0.5j * T)))
            ch = mp.cosh(mp.pi * T / 2 - 1j * mp.pi * (1 + 2 * eps * nu) / 4)
            c = 1.5 - eps * nu - 1j * T
            if kind == 'pd':
                H = mp.gamma(c + 1) / 2 ** (c + 1)
            elif kind == 'grad':
                H = -(mp.gamma(c - 1) / 2 ** (c - 1) + 2 * mp.gamma(c) / 2 ** c + mp.gamma(c + 1) / 2 ** (c + 1))
            else:
                raise ValueError(kind)
            coef.append(complex(0.5 * mp.exp(-1j * theta) * ch * Q * H))
            expo.append(complex(c - 1))
    return dict(expo=np.array(expo), coef=np.array(coef))


def weak_clocks(T, m2, theta=0.0, kind='pd'):
    """The O(lam) single-exchange signal written as  Shat_NA/lam = sum_i A_i r^(d_i) cos(omega_i ln r + phi_i),
       omega_i >= 0. Returns a list of dicts (omega, decay d, A, phi), slowest clock first."""
    W = weak_single_exchange(T, m2, theta, kind)
    out = []
    for E, C in zip(W['expo'], W['coef']):
        w = E.imag
        out.append(dict(omega=abs(w), decay=E.real, A=abs(C), phi=float(np.angle(C)) * (1.0 if w >= 0 else -1.0)))
    return sorted(out, key=lambda z: z['omega'])


def twofield_soft(lam, m2, eps):
    """
    Exact soft factor at T = m2_12 = 0 (two-field limit, any lam): G_s1(y) ⊃ s_eps y^(3/2 - eps nu),
    nu = sqrt(9/4 - m2 - lam^2), with G_nu(p) of Sec. IV and
        s_eps = i 2^(-1/2-eps nu) Gamma(2 eps nu) / cosh(pi lam/2)
                x [ e^{pi lam/2} 2^{-i lam} G_nu(i lam/2)/Gamma(1/2+eps nu-i lam) - (lam -> -lam) ].
    On the Darboux-flat family, multiply by cos(alpha) = lam/Lambda and replace lam -> Lambda, m2 -> m2_11.
    Returns (s_eps, kappa = -eps nu).
    """
    with mp.workdps(25):
        nu = mp.sqrt(mp.mpc(2.25 - m2 - lam ** 2))
        G = lambda p: mp.gamma(0.75 + nu / 2) * mp.gamma(0.75 - nu / 2) / (mp.gamma(0.75 + nu / 2 + p) * mp.gamma(0.75 - nu / 2 + p))
        pre = 1j * 2 ** (-0.5 - eps * nu) * mp.gamma(2 * eps * nu) / mp.cosh(mp.pi * lam / 2)
        br = (mp.exp(mp.pi * lam / 2) * 2 ** (-1j * lam) * G(0.5j * lam) / mp.gamma(0.5 + eps * nu - 1j * lam)
              - mp.exp(-mp.pi * lam / 2) * 2 ** (1j * lam) * G(-0.5j * lam) / mp.gamma(0.5 + eps * nu + 1j * lam))
        return complex(pre * br), complex(-eps * nu)


def legendre_mellin3F2(b, mu, nup, a):
    """int_1^oo ds (s^2-1)^b P^mu_nup(s) (1+s)^-a  =  2^(2b-a+1) Gamma(al) Gamma(rho-nup-al)/[Gamma(1-mu) Gamma(rho-nup)]
       x 3F2(-nup, -nup-mu, al; 1-mu, rho-nup; 1),  al = b - mu/2 + 1,  rho = a - b - mu/2."""
    al = b - mu / 2 + 1
    rho = a - b - mu / 2
    return (2 ** (2 * b - a + 1) * mp.gamma(al) * mp.gamma(rho - nup - al) / (mp.gamma(1 - mu) * mp.gamma(rho - nup))
            * mp.hyp3f2(-nup, -nup - mu, al, 1 - mu, rho - nup, 1))


def weak_hard_double(T, m2, c, theta):
    """
    Hard factor of the double exchange pidot_c sigma_j sigma_theta at O(lam), isotropic masses, any T:
        H(c)/lam = int dv v^(c-4) G_pd(v) G_theta(v) / lam  (two legs at k_S, Euclidean),
    as Legendre-Mellin integrals in closed form (3F2 at unit argument).
    """
    with mp.workdps(25):
        nu = mp.sqrt(mp.mpc(2.25 - m2 - T ** 2)); nup = nu - 0.5
        J0 = (2 ** (-1 - 1j * T) * mp.gamma(1 + 1j * T) * mp.gamma(1j * T)
              * mp.gamma(0.75 + nu / 2 - 0.5j * T) * mp.gamma(0.75 - nu / 2 - 0.5j * T)
              / (mp.gamma(0.75 + nu / 2 + 0.5j * T) * mp.gamma(0.75 - nu / 2 + 0.5j * T)))
        w0 = 1 / (2 * T)
        wp = -mp.exp(mp.pi * T) * mp.sinh(mp.pi * T) * J0 / (2 * mp.pi * T)
        wm = -mp.exp(-mp.pi * T) * mp.sinh(mp.pi * T) * mp.conj(J0) / (2 * mp.pi * T)
        K0 = lambda a: 1j * mp.gamma(1 - 1j * T) * 2 ** (-1j * T) * legendre_mellin3F2(0.5j * T, 1j * T, nup, a)
        Kr = lambda a: 2 * mp.gamma(1 + 1j * T) * legendre_mellin3F2(0.5j * T, -1j * T, nup, a)
        c = mp.mpc(c)
        Hp = mp.gamma(c + 1) * (w0 * K0(c + 1) + wm * Kr(c + 1))
        Hm = mp.gamma(c + 1) * (w0 * mp.conj(K0(mp.conj(c) + 1)) + wp * mp.conj(Kr(mp.conj(c) + 1)))
        return complex(0.5 * (mp.exp(-1j * theta) * Hp + mp.exp(1j * theta) * Hm))


def weak_double_exchange(T, m2, theta_j=0.0, theta_k=np.pi / 2):
    """O(lam^2) squeezed signal of pidot_c sigma_theta_j sigma_theta_k (isotropic, any T):
       Shat_NA/lam^2 = Re sum coef r^expo (four exponents)."""
    W = weak_mixing_soft(T, m2)
    expo, coef = [], []
    for fam, Z, kk, sgn in (('+', W['Zp'], W['kp'], -1), ('-', W['Zm'], W['km'], +1)):
        for eps in (1, -1):
            kap = kk[eps]; c = 1.5 + kap
            s_j = 0.5 * np.exp(sgn * 1j * theta_j) * Z[eps]
            s_k = 0.5 * np.exp(sgn * 1j * theta_k) * Z[eps]
            tot = s_j * weak_hard_double(T, m2, c, theta_k) + s_k * weak_hard_double(T, m2, c, theta_j)
            expo.append(0.5 + kap); coef.append(0.5 * tot)
    return dict(expo=np.array(expo), coef=np.array(coef))


# ================================================================================================================
# 5. Triangle grids, templates and cosines (same conventions as FastShapes.py)
# ================================================================================================================

def make_triangle_grid(n1=60, n2=60, x1_min=1e-3):
    x1_vals = np.geomspace(x1_min, 1.0, n1)
    k1s, k2s = [], []
    for x1 in x1_vals:
        lo = max(x1, 1 - x1)
        for x2 in np.linspace(lo, 1.0, n2):
            k1s.append(x1); k2s.append(x2)
    return np.array(k1s), np.array(k2s), np.ones(len(k1s))


def _correlation_grid(n1=50, n2=20, x1_min=1e-3):
    x1 = np.geomspace(x1_min, 1.0, n1)
    w1 = np.gradient(x1)
    X1, X2, W = [], [], []
    for x1i, w1i in zip(x1, w1):
        lo = max(x1i, 1 - x1i)
        x2 = np.linspace(lo, 1.0, n2)
        w2 = np.full(n2, (1.0 - lo) / (n2 - 1)); w2[0] *= 0.5; w2[-1] *= 0.5
        X1.append(np.full(n2, x1i)); X2.append(x2); W.append(w1i * w2)
    return np.concatenate(X1), np.concatenate(X2), np.concatenate(W)


def template(name, k1, k2, k3):
    kt = k1 + k2 + k3
    e1, e2, e3 = k1 / kt, k2 / kt, k3 / kt
    loc = e1 ** 2 / (e2 * e3) + e2 ** 2 / (e1 * e3) + e3 ** 2 / (e1 * e2)
    if name == 'equilateral':
        return e1 * e2 * e3
    if name == 'local':
        return loc
    if name == 'orthogonal':
        sym = (e1 / e2 + e2 / e1) + (e2 / e3 + e3 / e2) + (e3 / e1 + e1 / e3)
        return -3 * loc - 8 + 3 * sym
    raise ValueError(name)


def cosine(vertex, table, template_name='equilateral', grid=None):
    x1, x2, w = _correlation_grid() if grid is None else grid
    k1, k2, k3 = x1, x2, np.ones_like(x1)
    S = shape(vertex, k1, k2, k3, table)
    St = template(template_name, k1, k2, k3)
    return np.sum(w * S * St) / np.sqrt(np.sum(w * S ** 2) * np.sum(w * St ** 2))


def _scan_one(args):
    vertex, pars, templates, grid = args
    tab = build_kernel_table(*pars)
    x1, x2, w = grid
    S = shape(vertex, x1, x2, np.ones_like(x1), tab)
    out = []
    for tn in templates:
        St = template(tn, x1, x2, np.ones_like(x1))
        out.append(np.sum(w * S * St) / np.sqrt(np.sum(w * S ** 2) * np.sum(w * St ** 2)))
    return out


def scan_cosine_grid(vertex, points, templates=('equilateral', 'local', 'orthogonal'), n1=50, n2=20, x1_min=1e-3,
                     n_jobs=1):
    """Cosines of vertex with templates for a list of parameter points (m2_11, m2_22, m2_12, lam, T)."""
    grid = _correlation_grid(n1, n2, x1_min)
    tasks = [(vertex, p, templates, grid) for p in points]
    if n_jobs == 1:
        return np.array([_scan_one(t) for t in tasks])
    from concurrent.futures import ProcessPoolExecutor
    import os
    with ProcessPoolExecutor(max_workers=os.cpu_count() if n_jobs == -1 else n_jobs) as pool:
        return np.array(list(pool.map(_scan_one, tasks)))

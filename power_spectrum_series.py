"""
Exact power spectrum of three-field inflation with torsion, from two convergent series.

Theory (sound speed c_s = 1, units H = 1):

    a^-3 L2 = 1/2 pi_dot^2 + 1/2 s_a_dot^2 - (gradients) - 1/2 m2_ab s_a s_b
              + lam * pi_dot * s_1 + T * (s_1_dot s_2 - s_2_dot s_1),

with five parameters: the symmetric mass matrix (m2_11, m2_22, m2_12) in units of H^2,
the linear mixing lam = rho/H and the torsion T = omega_2/H.

Result:  R = Delta_zeta^2 / Delta_zeta,0^2,  with Delta_zeta,0^2 = H^4/(4 pi^2 f_pi^4)  (R = 1 at lam = 0).

Method (series notes, Secs. 5-9):

    R = lam^2 sinh(pi L)/(pi L) |J|^2 + (2T - lam^2 I0)^2 / L^2,        L = sqrt(lam^2 + 4 T^2),

where J (rotating mode) and I0 (zero mode) are finite-part integrals of the Bunch-Davies kernels Psi = (h, g),

    J = FP int_1^oo h_rot(s)/(s^2 - 1) ds,        I0 = int_1^oo h_zero(s)/(s^2 - 1) ds.

The kernels solve  [d_s (1-s^2) d_s - K + lam^2 P1/(1-s^2) + T (2 s d_s + 1) Jm] Psi = 0  and are built from
  * a Frobenius series at s = 1, in w = (s-1)/(s+1):     Psi   = sum_n c_n w^(n+p),
  * four series at s = infinity:                          Phi_b = sum_k e_k s^-(1/2 + kappa_b + 2k),
joined at s = s0 by Psi = sum_b C_b Phi_b. Both series converge geometrically; at the default joining point
(the tribonacci constant) each term gains a factor 0.296.

Usage:

    from power_spectrum_series import power_spectrum
    power_spectrum(m2_11=2.5, m2_22=2.5, m2_12=0.0, lam=1.0, T=0.7)          # 1.5836151388381148
    power_spectrum(2.5, 2.5, 0.0, 1.0, 0.7, digits=30, full_output=True)    # all intermediate results
"""
import math
import mpmath as mp

TRIBONACCI = 1.8392867552141612    # default joining point s0: then w0 = 1/s0^2 and both series converge alike


# ----------------------------------------------------------------------------------------------------------------
# 1. The kernel system and its two recurrences
# ----------------------------------------------------------------------------------------------------------------

class KernelSystem:
    """Coefficient matrices of the kernel system for given parameters (2x2 mpmath matrices, components (h, g))."""

    def __init__(self, m2_11, m2_22, m2_12, lam, T):
        self.m11, self.m22, self.m12 = mp.mpf(m2_11), mp.mpf(m2_22), mp.mpf(m2_12)
        self.lam, self.T = mp.mpf(lam), mp.mpf(T)
        self.Lam = mp.sqrt(self.lam**2 + 4 * self.T**2)

        self.I = mp.eye(2)
        self.P1 = mp.matrix([[1, 0], [0, 0]])
        self.Jm = mp.matrix([[0, -1], [1, 0]])
        self.K = mp.matrix([[self.m11 + self.lam**2 - 2, self.m12],
                            [self.m12, self.m22 - 2]])
        self.M = self.K - self.lam**2 * self.P1

    def R(self, v):
        """Recurrence at s = 1 (notes Eq. 6.4):  R0(v) c_n + R1(v) c_{n-1} + R2(v) c_{n-2} = 0,  v = n + p."""
        l2, T, I, P1, Jm = self.lam**2, self.T, self.I, self.P1, self.Jm
        R0 = v**2 * I + l2 / 4 * P1 - T * v * Jm
        R1 = -2 * (v - 1)**2 * I - l2 / 2 * P1 + self.K - T * Jm
        R2 = (v - 2)**2 * I + l2 / 4 * P1 + T * (v - 2) * Jm
        return R0, R1, R2

    def T0(self, a):
        """Recurrence at s = oo (notes Eq. 7.4):  T0(a_k) e_k + T1(a_k - 2) e_{k-1} + T2(a_k - 4) e_{k-2} = 0."""
        return a * (1 - a) * self.I - self.M - self.lam**2 * self.P1 + self.T * (1 - 2 * a) * self.Jm

    def T1(self, a):
        return 2 * a**2 * self.I + self.M - self.T * (1 - 2 * a) * self.Jm

    def T2(self, a):
        return -a * (a + 1) * self.I

    def kappas(self):
        """
        The four late-time exponents +-kappa_1, +-kappa_2 (sigma ~ x^(3/2 + kappa)), roots of the biquadratic
        kappa^4 + (m11 + m22 + lam^2 + 4T^2 - 9/2) kappa^2 + (m11 + lam^2 - 9/4)(m22 - 9/4) - m12^2 = 0.
        """
        A = self.m11 + self.lam**2 - mp.mpf(9) / 4
        D = self.m22 - mp.mpf(9) / 4
        B = A + D + 4 * self.T**2
        C = A * D - self.m12**2
        disc = mp.sqrt(mp.mpc(B**2 - 4 * C))
        k1, k2 = mp.sqrt((-B + disc) / 2), mp.sqrt((-B - disc) / 2)
        return [k1, -k1, k2, -k2]


def null_vector(A):
    """A non-zero vector in the kernel of a singular 2x2 matrix (the better conditioned of the two choices)."""
    v1 = mp.matrix([A[1, 1], -A[1, 0]])
    v2 = mp.matrix([A[0, 1], -A[0, 0]])
    return v1 if mp.norm(v1) > mp.norm(v2) else v2


# ----------------------------------------------------------------------------------------------------------------
# 2. Series at s = 1  (Frobenius in w = (s-1)/(s+1))
# ----------------------------------------------------------------------------------------------------------------

def series_at_one(ks, p, c0, s0, n_terms, tol):
    """
    Psi(s0), Psi'(s0) and the partial integral  FP int_1^s0 h(s)/(s^2-1) ds = (1/2) sum_n [c_n]_h w0^(n+p)/(n+p).
    p is the exponent at s = 1 and c0 the leading vector (notes Sec. 6.4).
    n_terms: fixed number of terms, or None to stop when four consecutive terms are below tol.
    Also returns the largest term met (for the precision budget) and the number of terms used.
    """
    w0 = (s0 - 1) / (s0 + 1)
    c0 = mp.matrix(c0)
    zero = mp.matrix([0, 0])

    Psi = c0 * w0**p
    dPsi_dw = c0 * p * w0**(p - 1)
    integral = c0[0] * w0**p / (2 * p) if p != 0 else mp.mpc(0)      # for p = 0 the n = 0 term is absent (h = 0)
    largest = mp.norm(Psi) + abs(integral)

    c_older, c_old = zero, c0
    n, small = 0, 0
    while (n < n_terms) if n_terms else (small < 4):
        n += 1
        v = n + p
        R0, R1, R2 = ks.R(v)
        c = mp.lu_solve(R0, -(R1 * c_old + R2 * c_older))
        term = c * w0**v
        Psi += term
        dPsi_dw += term * v / w0
        integral += term[0] / (2 * v)
        size = mp.norm(term) * (1 + abs(v))
        largest = max(largest, size)
        small = small + 1 if size < tol * largest else 0
        c_older, c_old = c_old, c

    dPsi_ds = dPsi_dw * 2 / (s0 + 1)**2
    return Psi, dPsi_ds, integral, largest, n


# ----------------------------------------------------------------------------------------------------------------
# 3. Series at s = infinity  (power laws times series in 1/s^2)
# ----------------------------------------------------------------------------------------------------------------

def series_at_infinity(ks, kappa, s0, n_terms, tol):
    """
    Phi(s0), Phi'(s0) and the tail integral  int_s0^oo Phi_h(s)/(s^2-1) ds = sum_k F_k s0^-(a_k+1)/(a_k+1),
    for the solution Phi = sum_k e_k s^-a_k,  a_k = 1/2 + kappa + 2k,  with partial sums F_k = sum_{i<=k} [e_i]_h.
    n_terms: fixed number of terms, or None to stop when four consecutive terms are below tol.
    """
    a0 = mp.mpf(1) / 2 + kappa
    e0 = null_vector(ks.T0(a0))
    e0 = e0 / mp.norm(e0)
    zero = mp.matrix([0, 0])

    Phi = e0 * s0**(-a0)
    dPhi = -a0 * e0 * s0**(-a0 - 1)
    F = e0[0]
    integral = F * s0**(-a0 - 1) / (a0 + 1)
    largest = mp.norm(Phi) * (1 + abs(a0))

    e_older, e_old = zero, e0
    k, small = 0, 0
    while (k < n_terms) if n_terms else (small < 4):
        k += 1
        a = a0 + 2 * k
        T0 = ks.T0(a)
        if abs(mp.det(T0)) < mp.mpf(10)**(-mp.mp.dps // 2) * (1 + abs(a))**4:
            raise ValueError('resonant exponents at infinity (kappa_b - kappa_c is an even integer); '
                             'perturb the masses slightly')
        e = mp.lu_solve(T0, -(ks.T1(a - 2) * e_old + ks.T2(a - 4) * e_older))
        term = e * s0**(-a)
        Phi += term
        dPhi += -a * term / s0
        F += e[0]
        dint = F * s0**(-a - 1) / (a + 1)
        integral += dint
        size = mp.norm(term) * (1 + abs(a)) + abs(dint)
        largest = max(largest, size)
        small = small + 1 if size < tol * largest else 0
        e_older, e_old = e_old, e

    return Phi, dPhi, integral, largest, k


# ----------------------------------------------------------------------------------------------------------------
# 4. Joining the two series: the late-time integral of one Bunch-Davies kernel
# ----------------------------------------------------------------------------------------------------------------

def late_time_integral(ks, p, c0, s0, n_terms, tol):
    """
    FP int_1^oo h(s)/(s^2-1) ds for the kernel with exponent p and leading vector c0 at s = 1.
    Also returns the connection coefficients C_b (Psi = sum_b C_b Phi_b), which are the late-time
    amplitudes of the massive fields (notes Eq. 5.5), the largest term met and the number of terms used.
    """
    Psi, dPsi, integral_one, largest, n_max = series_at_one(ks, p, c0, s0, n_terms, tol)

    A = mp.matrix(4, 4)
    tails = []
    for b, kappa in enumerate(ks.kappas()):
        Phi, dPhi, integral_inf, big, k = series_at_infinity(ks, kappa, s0, n_terms, tol)
        for i, value in enumerate([Phi[0], Phi[1], dPhi[0], dPhi[1]]):
            A[i, b] = value
        tails.append(integral_inf)
        largest, n_max = max(largest, big), max(n_max, k)

    C = mp.lu_solve(A, mp.matrix([Psi[0], Psi[1], dPsi[0], dPsi[1]]))
    integral = integral_one + sum(C[b] * tails[b] for b in range(4))
    largest = max(largest, max(abs(C[b] * tails[b]) for b in range(4)))
    return integral, C, largest, n_max


# ----------------------------------------------------------------------------------------------------------------
# 5. The power spectrum
# ----------------------------------------------------------------------------------------------------------------

def power_spectrum(m2_11, m2_22, m2_12, lam, T, digits=15, n_terms=None, s0=TRIBONACCI, full_output=False):
    """
    Exact late-time power spectrum R = Delta_zeta^2 / Delta_zeta,0^2.

    Parameters
    ----------
    m2_11, m2_22, m2_12 : entries of the symmetric mass matrix of (sigma_1, sigma_2), in units of H^2
    lam                 : linear mixing lambda = rho/H (pi_dot_c sigma_1)
    T                   : torsion T = omega_2/H
    digits              : target number of significant digits. The working precision is digits + 0.7 L + 10,
                          because about 0.68 L digits cancel in J (notes Sec. 9.4)
    n_terms             : number of terms kept in each series. Default (None): each series runs until its terms are
                          negligible, and the working precision is raised automatically if the terms grow before
                          they converge (large L)
    s0                  : joining point of the two series, s0 > 1 (default: tribonacci constant, optimal)
    full_output         : if True, return a dict with all intermediate results (high-precision mpmath numbers)

    Returns
    -------
    R as a float, or a dict (keys: R, rotating, zero_mode, J, I0, Lambda, kappas, C_rot, C_zero, n_terms, dps).

    Validity: all late-time exponents must satisfy |Re kappa| < 3/2 (no field lighter than the boundary of
    convergence, which includes the Darboux-flat family), and they must be non-resonant (generic masses).
    """
    lam_f, T_f = float(lam), float(T)
    Lam_f = math.hypot(lam_f, 2 * T_f)

    if lam_f == 0:          # pi_c decouples: free Goldstone boson
        out = dict(R=mp.mpf(1), rotating=mp.mpf(0), zero_mode=mp.mpf(1), J=None, I0=None, Lambda=Lam_f)
        return out if full_output else 1.0

    # Working precision: about 0.68 L digits cancel in J (notes Sec. 9.4); more digits are added below if the
    # terms of the series grow before they converge (this happens at large L).
    extra = 10
    for attempt in range(4):
        dps = int(digits + 0.7 * Lam_f + extra)
        with mp.workdps(dps):
            ks = KernelSystem(m2_11, m2_22, m2_12, lam, T)
            s0_mp = mp.mpf(s0)
            tol = mp.mpf(10)**(-(digits + 0.7 * Lam_f + 5))
            kappas = ks.kappas()
            if max(abs(mp.re(k)) for k in kappas) >= 1.5:
                raise ValueError('a late-time exponent has |Re kappa| >= 3/2: the late-time integrals diverge '
                                 '(too light a field, e.g. the Darboux-flat family)')
            if min(abs(k) for k in kappas) < mp.mpf(10)**(-dps // 2) or abs(kappas[0] - kappas[2]) < mp.mpf(10)**(-dps // 2):
                raise ValueError('degenerate late-time exponents (kappa = 0 or kappa_1 = kappa_2); perturb the masses')

            lam_mp, T_mp, Lam = ks.lam, ks.T, ks.Lam

            # rotating mode: p = i L/2, c0 = 2^p (1, T/p)
            p = 1j * Lam / 2
            J, C_rot, big_rot, n_rot = late_time_integral(ks, p, [2**p, 2**p * T_mp / p], s0_mp, n_terms, tol)
            rotating = lam_mp**2 * mp.sinh(mp.pi * Lam) / (mp.pi * Lam) * abs(J)**2

            # zero mode: p = 0, c0 = (0, 1); its kernel is real on s > 1
            I0, C_zero, big_zero, n_zero = late_time_integral(ks, mp.mpf(0), [0, 1], s0_mp, n_terms, tol)
            I0 = mp.re(I0)
            zero_mode = (2 * T_mp - lam_mp**2 * I0)**2 / Lam**2

            R = rotating + zero_mode

            # precision budget: digits lost to cancellation = log10(largest term / result)
            # (rotating channels: relative to |J|; zero mode: an error dI0 shifts R by about 2 lam^2 dI0 / L)
            lost = max(float(mp.log10(big_rot / abs(J))), float(mp.log10(1 + 2 * big_zero * lam_mp**2 / Lam)), 0.0)
            spare = dps - digits - lost
            if spare >= 5:
                break
            extra += int(6 - spare) + 5

    if not full_output:
        return float(R)
    return dict(R=R, rotating=rotating, zero_mode=zero_mode, J=J, I0=I0, Lambda=Lam,
                kappas=kappas, C_rot=C_rot, C_zero=C_zero, n_terms=max(n_rot, n_zero), dps=dps)


if __name__ == '__main__':
    # worked example of the notes (Sec. 10): R = 1.583615138838114845021845...
    out = power_spectrum(2.5, 2.5, 0.0, 1.0, 0.7, digits=25, full_output=True)
    print('R  =', mp.nstr(out['R'], 25))
    print('J  =', mp.nstr(out['J'], 20))
    print('I0 =', mp.nstr(out['I0'], 20))

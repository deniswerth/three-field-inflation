import numpy as np


class theory:
    """
    Hamiltonian tensors of the 5-parameter three-field theory and the u-tensors of the cosmological flow.

    Lagrangian (see Parameters.py; index 0 = pi_c, 1 = sigma_1, 2 = sigma_2):
      a^-3 L2 = 1/2 pi_dot^2 + 1/2 s_a_dot^2 - gradients - 1/2 m2_ab s_a s_b + rho pi_dot s_1 + omega (s_1_dot s_2 - s_2_dot s_1)
      a^-3 L3 = alpha_a pi_dot^2 s_a + beta_ab-monomials pi_dot s_a s_b + gamma_abc-monomials s_a s_b s_c - kappa_a (d_i pi)^2 s_a/a^2
    with rho = lambda H, omega = T H and m2_ab given in units of H^2.

    Conjugate momenta, p_alpha = a^-3 dL/d(phi_alpha_dot), at linear order (enough for the cubic Hamiltonian):
      p_pi = pi_dot + rho s_1,   p_1 = s_1_dot + omega s_2,   p_2 = s_2_dot - omega s_1

    Hamiltonian in the CosmoFlow convention (2402.03693, Eq. 2.8):
      H = a^3 [ 1/2 Delta pp - I_ab p_a phi_b - 1/2 M phi phi - 1/2 (A phi phi phi + B phi phi p + C p p phi + D p p p) ]
    (I is stored with the momentum index first, as in the CosmoFlow code), with
      Delta = 1,   I_{pi 1} = rho,  I_{12} = -I_{21} = omega,
      M_{pi pi} = -k^2/a^2,   M_{ab} = -(k^2/a^2 + omega^2) delta_ab - m2_ab - rho^2 delta_a1 delta_b1,
    and, from H3 = -L3 with pi_dot = p_pi - rho_a s_a, rho_a = (rho, 0),
      C_{pi pi a} = 2 alpha_a
      B_{a b pi}  = beta_ab - 2 (alpha_a rho_b + alpha_b rho_a)
      A_{abc}     = Sym[2 alpha_a rho_b rho_c - beta_ab rho_c] + gamma_abc/3
      A_{pi pi a} = (2/3) kappa_a (k_pi . k_pi')/a^2      (two pi legs, momentum-conserving sign flip included)
      D = 0
    where beta_ab, gamma_abc are the fully symmetric tensors with
      1/2 beta_ab pi_dot s_a s_b = sum of beta monomials,   1/6 gamma_abc s_a s_b s_c = sum of gamma monomials.
    """

    def __init__(self, N, Nfield, interpolated):
        self.N = N
        self.Nfield = Nfield
        self.interpolated = interpolated

        # unpack interpolators
        (self.H_f, self.m2_11_f, self.m2_22_f, self.m2_12_f, self.lambda_f, self.T_f,
         self.dH_f, self.a_f, self.scale_f, self.dscale_f) = interpolated[:10]
        cubic_f = interpolated[10:21]

        # evaluate everything at N
        self.H = self.H_f(N)
        self.m2_11, self.m2_22, self.m2_12 = self.m2_11_f(N), self.m2_22_f(N), self.m2_12_f(N)
        self.lam, self.T = self.lambda_f(N), self.T_f(N)
        # dimensionful couplings
        self.m2_ab = self.H**2 * np.array([[self.m2_11, self.m2_12], [self.m2_12, self.m2_22]])
        self.rho = self.lam * self.H
        self.omega = self.T * self.H
        self.dH = self.dH_f(N)
        self.a = self.a_f(N)
        self.scale = self.scale_f(N)
        self.dscale = self.dscale_f(N)
        (self.alpha_1, self.alpha_2, self.beta_11, self.beta_12, self.beta_22,
         self.gamma_111, self.gamma_112, self.gamma_122, self.gamma_222,
         self.kappa_1, self.kappa_2) = [f(N) for f in cubic_f]

        # symmetric coupling tensors in sigma space (indices 0, 1 <-> sigma_1, sigma_2)
        rho = np.array([self.rho, 0.])
        alpha = np.array([self.alpha_1, self.alpha_2])
        beta = np.array([[2 * self.beta_11, self.beta_12],
                         [self.beta_12, 2 * self.beta_22]])
        gamma = np.zeros((2, 2, 2))
        gamma[0, 0, 0] = 6 * self.gamma_111
        gamma[1, 1, 1] = 6 * self.gamma_222
        for idx in [(0, 0, 1), (0, 1, 0), (1, 0, 0)]:
            gamma[idx] = 2 * self.gamma_112
        for idx in [(0, 1, 1), (1, 0, 1), (1, 1, 0)]:
            gamma[idx] = 2 * self.gamma_122
        self.rho_vec, self.alpha_vec, self.kappa_vec = rho, alpha, np.array([self.kappa_1, self.kappa_2])

        # momentum-independent pieces of the cubic tensors (computed once per time step)
        T = 2 * np.einsum('a,b,c->abc', alpha, rho, rho) - np.einsum('ab,c->abc', beta, rho)
        self.A_sss = sum(np.transpose(T, p) for p in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]) / 6 \
                     + gamma / 3
        self.B_ssp = beta - 2 * (np.outer(alpha, rho) + np.outer(rho, alpha))
        self.C_pps = 2 * alpha

    def k_mode(self, N_exit):
        """mode crossing the horizon at N_exit"""
        return self.a_f(N_exit) * self.H_f(N_exit)

    # ------------------------------------------------------------ quadratic theory tensors
    def Delta_ab(self):
        return np.eye(self.Nfield)

    def I_ab(self):
        Iab = np.zeros((self.Nfield, self.Nfield))
        Iab[0, 1] = self.rho
        Iab[1, 2] = self.omega
        Iab[2, 1] = -self.omega
        return Iab

    def M_ab(self, k):
        Mab = np.zeros((self.Nfield, self.Nfield))
        Mab[0, 0] = -k**2 / self.a**2
        Mab[1:, 1:] = (-(k**2 / self.a**2 + self.omega**2) * np.eye(2)
                       - self.m2_ab
                       - np.outer(self.rho_vec, self.rho_vec))      # rho^2 on sigma_1 only
        return Mab

    # ------------------------------------------------------------ cubic theory tensors
    def _A_grad(self, k1, k2, k3):
        """(2/3) kappa_a (k_i . k_j) on the three slots where two pi's meet one sigma (no 1/a^2)"""
        A = np.zeros((self.Nfield, self.Nfield, self.Nfield))
        k1k2 = (k3**2 - k1**2 - k2**2) / 2
        k1k3 = (k2**2 - k1**2 - k3**2) / 2
        k2k3 = (k1**2 - k2**2 - k3**2) / 2
        c = 2. / 3. * self.kappa_vec
        A[0, 0, 1:] = c * k1k2
        A[0, 1:, 0] = c * k1k3
        A[1:, 0, 0] = c * k2k3
        return A

    def A_abc(self, k1, k2, k3):
        A = self._A_grad(k1, k2, k3) / self.a**2
        A[1:, 1:, 1:] += self.A_sss
        return A

    def A_abc_fast(self, k1, k2, k3):  # gradient part (times a^2), for initial conditions
        return self._A_grad(k1, k2, k3)

    def A_abc_slow(self, k1, k2, k3):  # mass-like part, for initial conditions
        A = np.zeros((self.Nfield, self.Nfield, self.Nfield))
        A[1:, 1:, 1:] = self.A_sss
        return A

    def B_abc(self, k1, k2, k3):  # B_{ab c} phi_a phi_b p_c
        B = np.zeros((self.Nfield, self.Nfield, self.Nfield))
        B[1:, 1:, 0] = self.B_ssp
        return B

    def C_abc(self, k1, k2, k3):  # C_{ab c} p_a p_b phi_c
        C = np.zeros((self.Nfield, self.Nfield, self.Nfield))
        C[0, 0, 1:] = self.C_pps
        return C

    def D_abc(self, k1, k2, k3):  # D_{abc} p_a p_b p_c
        return np.zeros((self.Nfield, self.Nfield, self.Nfield))

    # ------------------------------------------------------------ u-tensors (in e-folds, momenta rescaled by scale)
    def u_AB(self, k):
        Nf = self.Nfield
        H, s, ds = self.H, self.scale, self.dscale
        I = self.I_ab()
        uAB = np.zeros((2 * Nf, 2 * Nf))
        uAB[:Nf, :Nf] = -I / H
        uAB[:Nf, Nf:] = self.Delta_ab() / H / s
        uAB[Nf:, :Nf] = self.M_ab(k) / H * s
        uAB[Nf:, Nf:] = I.T / H - 3 * np.eye(Nf) + ds / s * np.eye(Nf) / H
        return uAB

    def u_ABC(self, k1, k2, k3):
        """
        u^a_bc = eps^ad H_dbc, with H_{phi phi phi} = -3A, H_{phi phi p} = -B, H_{p p phi} = -C, H_{p p p} = -3D;
        leg a carries k1, leg b carries k2, leg c carries k3.
        """
        Nf = self.Nfield
        H, s = self.H, self.scale
        A123 = self.A_abc(k1, k2, k3)
        B123, B132, B231 = self.B_abc(k1, k2, k3), self.B_abc(k1, k3, k2), self.B_abc(k2, k3, k1)
        C123, C132, C231 = self.C_abc(k1, k2, k3), self.C_abc(k1, k3, k2), self.C_abc(k2, k3, k1)
        D123 = self.D_abc(k1, k2, k3)

        f, p = slice(0, Nf), slice(Nf, 2 * Nf)
        uABC = np.zeros((2 * Nf, 2 * Nf, 2 * Nf))
        uABC[f, f, f] = -np.einsum('jki->ijk', B231) / H
        uABC[f, p, f] = -C123 / H / s
        uABC[f, f, p] = -np.einsum('ikj->ijk', C132) / H / s
        uABC[f, p, p] = -3. * D123 / H / s / s
        uABC[p, f, f] = 3. * A123 / H * s
        uABC[p, p, f] = np.einsum('ikj->ijk', B132) / H
        uABC[p, f, p] = B123 / H
        uABC[p, p, p] = np.einsum('jki->ijk', C231) / H / s
        return uABC

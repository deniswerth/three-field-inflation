import numpy as np
from scipy.integrate import solve_ivp

from Theory import theory

class solver():
    """
    Initial conditions and flow equations for the two- and three-point correlators of the phase-space variables
    X = (phi_0, phi_1, phi_2, p_0, p_1, p_2) (momenta rescaled by the scale function), and the solver integrating them.

    Two-point initial state: Bunch-Davies vacuum of decoupled massless fields for (phi, p_tilde), with p = p_tilde + I_S phi.
    This is exact at first order in the linear mixing I (needed for O(rho, omega) accuracy of pi_dot^2 vertices).

    Three-point initial state (argument ic):
      "iepsilon" (default) numerical i-epsilon: B = 0 and the cubic interactions are switched on adiabatically,
                           w(N) = [1 + tanh((N - N_init - switch_delay)/switch_width)]/2 multiplies u^A_BC
      "analytic"           exact tree-level massless Bunch-Davies correlators at first order in the mixing, no switching
    """

    def __init__(self, Nspan, Nfield, interpolated, Rtol, Atol, ic = "iepsilon", switch_delay = 1.0, switch_width = 0.1):

        self.Nspan = Nspan
        self.Nfield = Nfield
        self.interpolated = interpolated
        self.N_init = self.Nspan[0]
        self.Rtol = Rtol
        self.Atol = Atol
        # Initial conditions for the three-point functions:
        #   "iepsilon" (default): B = 0 at N_init and all cubic interactions switched on adiabatically,
        #                         w(N) = [1 + tanh((N - N_init - switch_delay)/switch_width)]/2  (numerical i-epsilon prescription)
        #   "analytic":           tree-level Bunch-Davies correlators of decoupled massless fields, exact at first order in the
        #                         linear mixing (canonical shift + rotation), cubic interactions always on
        if ic not in ("iepsilon", "analytic"):
            raise ValueError('ic must be "iepsilon" or "analytic"')
        self.ic = ic
        self.switch_delay = switch_delay
        self.switch_width = switch_width

        #Defining class for initial conditions at N = N_init
        self.initial = theory(self.N_init, self.Nfield, self.interpolated)

    #Numerical solver for the 2- and 3-pt functions simultaneously
    def Sigma_Re_init(self, k):
        """
        Define the real part of the initial 2-pt function
        """
        Nfield = self.Nfield
        s = self.initial.scale
        S = np.ones((Nfield, Nfield)) + (s-1)*np.eye(Nfield)
        SigmaAB_Re_init = np.zeros((2*Nfield, 2*Nfield))
        SigmaAB_Re_init[:Nfield, :Nfield] = self.initial.Delta_ab() * (1 + self.initial.H**2 * self.initial.a**2/k**2)
        SigmaAB_Re_init[Nfield:, Nfield:] = k**2/self.initial.a**2 * np.diag(1/np.diagonal(self.initial.Delta_ab())) *S*S
        SigmaAB_Re_init[Nfield:, :Nfield] = - self.initial.H * np.identity(Nfield) *S
        SigmaAB_Re_init[:Nfield, Nfield:] = - self.initial.H * np.identity(Nfield) *S


        return self.shift(1/(2*k*self.initial.a**2) * SigmaAB_Re_init)

    def Sigma_Im_init(self, k):
        """
        Define the imaginary part of the initial 2-pt function
        """
        Nfield = self.Nfield
        s = self.initial.scale
        S = np.ones((Nfield, Nfield)) + (s-1)*np.eye(Nfield)
        SigmaAB_Im_init = np.zeros((2*Nfield, 2*Nfield))
        SigmaAB_Im_init[Nfield:, :Nfield] = - np.identity(Nfield) *S
        SigmaAB_Im_init[:Nfield, Nfield:] = np.identity(Nfield) *S
        return self.shift(1/(2 * self.initial.a**3) * SigmaAB_Im_init)

    def T_shift(self):
        """
        X = T X_tilde with phi = phi_tilde, p = p_tilde + I_S phi (momenta rescaled by scale), I_S = (I + I^T)/2.
        The canonical shift removes the symmetric part of the linear mixing from the quadratic Hamiltonian; the antisymmetric
        part I_A = (I - I^T)/2 only rotates the fields, phi = R phi', R(t) = exp(-I_A (t - t_init)), which leaves the isotropic
        Bunch-Davies correlators of (phi, p_tilde) invariant.
        """
        Nfield = self.Nfield
        I = self.initial.I_ab()
        T = np.eye(2*Nfield)
        T[Nfield:, :Nfield] = self.initial.scale * (I + I.T) / 2
        return T

    def shift(self, Sigma):
        T = self.T_shift()
        return T @ Sigma @ T.T

    def massless_tree(self, k1, k2, k3, th, nq=12):
        """
        Tree-level Bunch-Davies three-point functions <X^a X^b X^c>(tau0) of the phase-space variables X = (phi, p),
        p = phi_dot (not rescaled), for decoupled massless fields in de Sitter, at the time of the theory object th.
        In-in formula with the i-epsilon contour rotated to tau = tau0 - i u (exact, no sub-horizon expansion):
            <Q(tau0)> = -2 Re int_0^inf du a(tau)^4 (1/6) h_def(tau) <X^d X^e X^f(tau) Q(tau0)>,
        where H_int = a^3 (1/6) h_def X^d X^e X^f, i.e. h_{phi phi phi} = -3A, h_{phi phi p} = -B, h_{p p phi} = -C, h_{p p p} = -3D.
        The momentum-dependent (gradient) part of A scales as 1/a^2 along the contour, the rest is held fixed.
        """
        Nf = self.Nfield
        H, a0 = th.H, th.a
        tau0 = -1. / (a0 * H)
        ks = (k1, k2, k3)
        kt = k1 + k2 + k3
        # Gauss-Legendre panels in u, geometric from u ~ |tau0| (where a(tau)^n varies) up to u ~ 80/kt (exp(-kt u) dead)
        gx, gw = np.polynomial.legendre.leggauss(nq)
        edges = np.concatenate([[0.], np.geomspace(min(abs(tau0), 1. / kt) * 1e-3, 80. / kt, 40)])
        u = np.concatenate([0.5 * (b - c) * gx + 0.5 * (b + c) for c, b in zip(edges[:-1], edges[1:])])
        w = np.concatenate([0.5 * (b - c) * gw for c, b in zip(edges[:-1], edges[1:])])
        nq = len(u)
        tau = tau0 - 1j * u
        a = -1. / (H * tau)

        def modes(k, t):  # phi_k(t) and p_k(t) = phi_k_dot without the factor exp(-i k t)
            phi = H / np.sqrt(2 * k**3) * (1 + 1j * k * t)
            p = -H**2 / np.sqrt(2 * k**3) * k**2 * t**2
            return phi, p

        # rotation generated by the antisymmetric part of I along the contour: R(tau) = exp(-I_A (t - t0)), H (t - t0) = ln(tau0/tau)
        I = th.I_ab()
        IA, IS = (I - I.T) / 2, (I + I.T) / 2
        lam, V = np.linalg.eig(IA)
        dt = np.log(tau0 / tau) / H
        R = np.einsum('ij,nj,jk->nik', V, np.exp(-lam[None, :] * dt[:, None]), np.linalg.inv(V))
        R6 = np.zeros((nq, 2 * Nf, 2 * Nf), complex)
        R6[:, :Nf, :Nf] = R
        R6[:, Nf:, Nf:] = R

        # bulk-to-boundary propagators G^{d a}(k) = <X~^d(tau) X~^a(tau0)> of (phi, p_tilde), shape (nq, 2Nf, 2Nf)
        G = []
        for k in ks:
            ph, pp = modes(k, tau)
            ph0, pp0 = modes(k, tau0 + 0j)
            g = np.zeros((nq, 2 * Nf, 2 * Nf), complex)
            for i in range(Nf):
                g[:, i, i] = ph * np.conj(ph0)
                g[:, i, Nf + i] = ph * np.conj(pp0)
                g[:, Nf + i, i] = pp * np.conj(ph0)
                g[:, Nf + i, Nf + i] = pp * np.conj(pp0)
            G.append(np.einsum('nde,nea->nda', R6, g))
        # X = T X~ with p = p_tilde + I_S phi (unrescaled momenta)
        T = np.eye(2 * Nf)
        T[Nf:, :Nf] = IS

        # phase-space cubic tensor h_def(k1, k2, k3): slow part and gradient part (to be multiplied by 1/a^2)
        def h_tensor(Afun, Bfun, Cfun, Dfun):
            f, p = slice(0, Nf), slice(Nf, 2 * Nf)
            h = np.zeros((2 * Nf,) * 3)
            h[f, f, f] = -3 * Afun(k1, k2, k3)
            h[f, f, p] = -Bfun(k1, k2, k3)
            h[f, p, f] = -np.einsum('ikj->ijk', Bfun(k1, k3, k2))
            h[p, f, f] = -np.einsum('jki->ijk', Bfun(k2, k3, k1))
            h[p, p, f] = -Cfun(k1, k2, k3)
            h[p, f, p] = -np.einsum('ikj->ijk', Cfun(k1, k3, k2))
            h[f, p, p] = -np.einsum('jki->ijk', Cfun(k2, k3, k1))
            h[p, p, p] = -3 * Dfun(k1, k2, k3)
            return h
        zero = lambda *q: np.zeros((Nf,) * 3)
        h_slow = h_tensor(th.A_abc_slow, th.B_abc, th.C_abc, th.D_abc)
        h_grad = h_tensor(th.A_abc_fast, zero, zero, zero)
        # cubic Hamiltonian in terms of (phi, p_tilde)
        h_slow = np.einsum('def,da,eb,fc->abc', h_slow, T, T, T)
        h_grad = np.einsum('def,da,eb,fc->abc', h_grad, T, T, T)

        T_slow = np.einsum('def,nda,neb,nfc->nabc', h_slow, *G, optimize=True)
        T_grad = np.einsum('def,nda,neb,nfc->nabc', h_grad, *G, optimize=True)
        weight = w * np.exp(-kt * u) * a**4   # exp(-i kt tau) of the bulk modes times exp(+i kt tau0) of the boundary modes
        Iint = np.einsum('n,nabc->abc', weight, T_slow) + np.einsum('n,nabc->abc', weight / a**2, T_grad)
        # back to (phi, p)
        return np.einsum('ad,be,cf,def->abc', T, T, T, -2 * Iint.real)

    def B_init(self, k1, k2, k3):
        """
        Initial three-point functions (Bunch-Davies, decoupled massless fields at N_init), with momenta rescaled by scale
        """
        Nfield = self.Nfield
        s = self.initial.scale
        B = self.massless_tree(k1, k2, k3, self.initial)
        npm = (np.arange(2 * Nfield) >= Nfield).astype(int)            # 1 for momentum indices
        return B * s**(npm[:, None, None] + npm[None, :, None] + npm[None, None, :])

    def f_init(self, k1, k2, k3):
        """
        Define the initial conditions for 2- and 3-pt functions
        """
        Nfield = self.Nfield
        return np.concatenate((np.reshape(self.Sigma_Re_init(k1), 2*Nfield*2*Nfield), np.reshape(self.Sigma_Re_init(k2), 2*Nfield*2*Nfield), np.reshape(self.Sigma_Re_init(k3), 2*Nfield*2*Nfield), 
                        np.reshape(self.Sigma_Im_init(k1), 2*Nfield*2*Nfield), np.reshape(self.Sigma_Im_init(k2), 2*Nfield*2*Nfield), np.reshape(self.Sigma_Im_init(k3), 2*Nfield*2*Nfield),
                        np.reshape(self.B_init(k1, k2, k3) if self.ic == "analytic" else np.zeros((2*Nfield,)*3), (2*Nfield)**3)))

    def switch(self, N):
        """adiabatic switching of the cubic interactions (numerical i-epsilon prescription)"""
        if self.ic == "analytic":
            return 1.
        return 0.5 * (1. + np.tanh((N - self.N_init - self.switch_delay) / self.switch_width))


    def df_dN(self, y, N, k1, k2, k3):
        """
        Define the flow equation for the 2- and 3-pt functions in a flatten way
        y is a flat array of dimension (2*Nfield*2*Nfield * 2*Nfield*2*Nfield * 2*Nfield*2*Nfield  * 2*Nfield*2*Nfield * 2*Nfield*2*Nfield * 2*Nfield*2*Nfield  *  2Nfield*2Nfield*2Nfield)
        for (Sigma_Re_k1, Sigma_Re_k2, Sigma_Re_k3, Sigma_Im_k1, Sigma_Im_k2, Sigma_Im_k2, B_Re)
        """
        Nfield = self.Nfield

        n = 2*Nfield*2*Nfield
        Sigma_Re_k1 = np.reshape(y[:n], (2*Nfield, 2*Nfield))
        Sigma_Re_k2 = np.reshape(y[n:n*2], (2*Nfield, 2*Nfield))
        Sigma_Re_k3 = np.reshape(y[n*2:n*3], (2*Nfield, 2*Nfield))
        Sigma_Im_k1 = np.reshape(y[n*3:n*4], (2*Nfield, 2*Nfield))
        Sigma_Im_k2 = np.reshape(y[n*4:n*5], (2*Nfield, 2*Nfield))
        Sigma_Im_k3 = np.reshape(y[n*5:n*6], (2*Nfield, 2*Nfield))
        B = np.reshape(y[n*6:], (2*Nfield, 2*Nfield, 2*Nfield))
    
        mdl = theory(N = N, Nfield = self.Nfield, interpolated = self.interpolated)
        uAB_k1 = mdl.u_AB(k1)
        uAB_k2 = mdl.u_AB(k2)
        uAB_k3 = mdl.u_AB(k3)
        w = self.switch(N)
        uABC_k1k2k3 = w * mdl.u_ABC(k1, k2, k3)
        uABC_k2k1k3 = w * mdl.u_ABC(k2, k1, k3)
        uABC_k3k1k2 = w * mdl.u_ABC(k3, k1, k2)


        #2-pt flow equations
        #k1 (Re)
        dSig1 = np.dot(uAB_k1, Sigma_Re_k1)
        dSig2 = np.einsum("bc, ac -> ab", uAB_k1, Sigma_Re_k1)
        dSig_dN_Re_k1 = dSig1 + dSig2
        #k2 (Re)
        dSig1 = np.dot(uAB_k2, Sigma_Re_k2)
        dSig2 = np.einsum("bc, ac -> ab", uAB_k2, Sigma_Re_k2)
        dSig_dN_Re_k2 = dSig1 + dSig2
        #k3 (Re)
        dSig1 = np.dot(uAB_k3, Sigma_Re_k3)
        dSig2 = np.einsum("bc, ac -> ab", uAB_k3, Sigma_Re_k3)
        dSig_dN_Re_k3 = dSig1 + dSig2

        #k1 (Im)
        dSig1 = np.dot(uAB_k1, Sigma_Im_k1)
        dSig2 = np.einsum("bc, ac -> ab", uAB_k1, Sigma_Im_k1)
        dSig_dN_Im_k1 = dSig1 + dSig2
        #k2 (Im)
        dSig1 = np.dot(uAB_k2, Sigma_Im_k2)
        dSig2 = np.einsum("bc, ac -> ab", uAB_k2, Sigma_Im_k2)
        dSig_dN_Im_k2 = dSig1 + dSig2
        #k3 (Im)
        dSig1 = np.dot(uAB_k3, Sigma_Im_k3)
        dSig2 = np.einsum("bc, ac -> ab", uAB_k3, Sigma_Im_k3)
        dSig_dN_Im_k3 = dSig1 + dSig2
        #Impose the imaginary part to be zero because of the commutation relation (except field and its conjugate momentum)
        for i in range(2*Nfield):
                for j in range(2*Nfield):
                    if i != Nfield + j and j != Nfield + i:
                        dSig_dN_Im_k1[i, j] = 0
                        dSig_dN_Im_k2[i, j] = 0
                        dSig_dN_Im_k3[i, j] = 0
        
        dSig_dN_Re_k1 = np.reshape(dSig_dN_Re_k1, (2*Nfield)**2)
        dSig_dN_Re_k2 = np.reshape(dSig_dN_Re_k2, (2*Nfield)**2)
        dSig_dN_Re_k3 = np.reshape(dSig_dN_Re_k3, (2*Nfield)**2)
        dSig_dN_Im_k1 = np.reshape(dSig_dN_Im_k1, (2*Nfield)**2)
        dSig_dN_Im_k2 = np.reshape(dSig_dN_Im_k2, (2*Nfield)**2)
        dSig_dN_Im_k3 = np.reshape(dSig_dN_Im_k3, (2*Nfield)**2)
        
        #3-pt flow equations
        dB1 = np.einsum("ad, dbc -> abc", uAB_k1, B)
        dB11 = np.einsum("ade, db, ec -> abc", uABC_k1k2k3, Sigma_Re_k2, Sigma_Re_k3)
        dB22 = np.einsum("ade, db, ec -> abc", uABC_k1k2k3, Sigma_Im_k2, Sigma_Im_k3)

        dB2 = np.einsum("bd, adc -> abc", uAB_k2, B)
        dB33 = np.einsum("bde, ad, ec -> abc", uABC_k2k1k3, Sigma_Re_k1, Sigma_Re_k3)
        dB44 = np.einsum("bde, ad, ec -> abc", uABC_k2k1k3, Sigma_Im_k1, Sigma_Im_k3)

        dB3 = np.einsum("cd, abd -> abc", uAB_k3, B)
        dB55 = np.einsum("cde, ad, be -> abc", uABC_k3k1k2, Sigma_Re_k1, Sigma_Re_k2)
        dB66 = np.einsum("cde, ad, be -> abc", uABC_k3k1k2, Sigma_Im_k1, Sigma_Im_k2)

        dB_dN = np.reshape(dB1 + dB2 + dB3 + dB11 - dB22 + dB33 - dB44 + dB55 - dB66, (2*Nfield)**3)

        #Concatenate all differential equations into a flatten array (right format for the solver)
        df_dN = np.concatenate((dSig_dN_Re_k1, dSig_dN_Re_k2, dSig_dN_Re_k3, dSig_dN_Im_k1, dSig_dN_Im_k2, dSig_dN_Im_k3, dB_dN))
        
        return df_dN

    def f_solution(self, k1, k2, k3):
        """
        Solve for 2- and 3-pt functions given k1, k2, k3 and a tensor of initial conditions
        """
        rtol, atol = self.Rtol, self.Atol
        Nfield = self.Nfield
        Nspan = self.Nspan

        f0 = self.f_init(k1, k2, k3)
        N_boundary = [Nspan[0], Nspan[-1]]

        sol = solve_ivp(lambda N, y: self.df_dN(y, N, k1, k2, k3), N_boundary, f0, t_eval = Nspan, dense_output = True, method = "DOP853", rtol = rtol, atol = atol, first_step = 1e-3)
        if not sol.success:
            raise RuntimeError("flow integration failed: " + sol.message + " -- round-off noise below Atol; use a larger Atol (e.g. 1e-14)")
        f = sol.y

        n = 2*Nfield*2*Nfield
        Nl = len(Nspan)
        Sigma_Re_k1 = np.reshape(f[:n], (2*Nfield, 2*Nfield, Nl))
        Sigma_Re_k2 = np.reshape(f[n:n*2], (2*Nfield, 2*Nfield, Nl))
        Sigma_Re_k3 = np.reshape(f[n*2:n*3], (2*Nfield, 2*Nfield, Nl))
        Sigma_Im_k1 = np.reshape(f[n*3:n*4], (2*Nfield, 2*Nfield, Nl))
        Sigma_Im_k2 = np.reshape(f[n*4:n*5], (2*Nfield, 2*Nfield, Nl))
        Sigma_Im_k3 = np.reshape(f[n*5:n*6], (2*Nfield, 2*Nfield, Nl))
        B           = np.reshape(f[n*6:], (2*Nfield, 2*Nfield, 2*Nfield, Nl))

        f = [Sigma_Re_k1, Sigma_Re_k2, Sigma_Re_k3, Sigma_Im_k1,Sigma_Im_k2, Sigma_Im_k3, B]

        return f



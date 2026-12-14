import numpy as np


class parameters:
    """
    Precompute background functions on a time grid (in e-folds) and provide fast interpolators
    for the 5-parameter three-field theory (pi_c, sigma_1, sigma_2):

      a^-3 L2 = 1/2 pi_dot^2 - 1/2 (d_i pi)^2/a^2 + 1/2 s_a_dot^2 - 1/2 (d_i s_a)^2/a^2 - 1/2 m2_ab s_a s_b
                + rho pi_dot s_1 + omega_2 (s_1_dot s_2 - s_2_dot s_1)                     (a, b = 1, 2)

    with the five parameters in Hubble units
      m2_11 = m^2_11/H^2,  m2_22 = m^2_22/H^2,  m2_12 = m^2_12/H^2   (symmetric mass matrix)
      lambda = rho/H      (linear mixing, with sigma_1 only)
      T = omega_2/H       (torsion)

    and all cubic interactions of the form pi_dot^2 s_a, pi_dot s_a s_b and s_a s_b s_c
    (plus the gradient coupling (d_i pi)^2 s_a that comes with rho in the EFT):

      a^-3 L3 = alpha_1 pi_dot^2 s_1 + alpha_2 pi_dot^2 s_2
              + beta_11 pi_dot s_1^2 + beta_12 pi_dot s_1 s_2 + beta_22 pi_dot s_2^2
              + gamma_111 s_1^3 + gamma_112 s_1^2 s_2 + gamma_122 s_1 s_2^2 + gamma_222 s_2^3
              - kappa_1 (d_i pi)^2 s_1/a^2 - kappa_2 (d_i pi)^2 s_2/a^2

    Each cubic coupling multiplies its monomial with unit weight. The non-linearly realised
    time diffeomorphisms of the EFT fix kappa_1 = rho/(2 f_pi^2) and contribute the same amount to alpha_1.

    Every argument is an array on the grid N_load. The cubic couplings are optional (default: zero).
    Field indexing (Nfield = 3): index 0 is pi_c, indices 1, 2 are sigma_1, sigma_2.
    """

    CUBIC = ('alpha_1', 'alpha_2', 'beta_11', 'beta_12', 'beta_22',
             'gamma_111', 'gamma_112', 'gamma_122', 'gamma_222', 'kappa_1', 'kappa_2')

    def __init__(self, N_load, H_load, m2_11_load, m2_22_load, m2_12_load, lambda_load, T_load, **cubic_load):

        self.N_load = np.asarray(N_load, float)
        n = len(self.N_load)
        as_grid = lambda x: np.asarray(x, float) * np.ones(n)

        self.H_load = as_grid(H_load)
        self.m2_11_load, self.m2_22_load, self.m2_12_load = as_grid(m2_11_load), as_grid(m2_22_load), as_grid(m2_12_load)
        self.lambda_load = as_grid(lambda_load)
        self.T_load = as_grid(T_load)

        # cubic couplings, e.g. alpha_1_load = ..., gamma_222_load = ...
        unknown = set(cubic_load) - {c + '_load' for c in self.CUBIC}
        if unknown:
            raise ValueError('unknown couplings: %s (allowed: %s)' % (sorted(unknown), [c + '_load' for c in self.CUBIC]))
        self.cubic_load = {c: as_grid(cubic_load.get(c + '_load', 0.)) for c in self.CUBIC}

        # dH is the derivative of H with respect to cosmic time: dH/dt = H dH/dN
        self.dH_load = self.H_load * np.gradient(self.H_load, self.N_load)

        # a = e^N, and the rescaling function of the momenta (k = 1 reference scale)
        self.k_load = 1.
        self.a_load = np.exp(self.N_load)
        a, H, dH, k = self.a_load, self.H_load, self.dH_load, self.k_load
        self.scale_load = a / (1. + a * H / k) / H
        self.dscale_load = (-dH / H**2 * a / (1. + a * H / k)
                            + a / (1. + a * H / k)
                            - a * (a * H**2 / k + a * dH / k) / (1. + a * H / k)**2 / H)

    # -------- FAST INTERPOLATORS --------
    def _f(self, arr):
        N_load = self.N_load
        return lambda N: np.interp(N, N_load, arr)

    def output(self):
        """
        List of interpolated functions, in the order expected by Theory.theory:
          [H, m2_11, m2_22, m2_12, lambda, T, dH, a, scale, dscale,
           alpha_1, alpha_2, beta_11, beta_12, beta_22, gamma_111, gamma_112, gamma_122, gamma_222, kappa_1, kappa_2]
        """
        quad = [self.H_load, self.m2_11_load, self.m2_22_load, self.m2_12_load, self.lambda_load, self.T_load,
                self.dH_load, self.a_load, self.scale_load, self.dscale_load]
        return [self._f(x) for x in quad] + [self._f(self.cubic_load[c]) for c in self.CUBIC]

# Twisting the Cosmological Collider — numerical supplement

Code and data for the paper

> **Twisting the Cosmological Collider: Exact Three-Field Solutions with Torsion**<br>
> Perseas Christodoulidis, Jinn-Ouk Gong, Evangelos I. Sfakianakis and Denis Werth<br>
> arXiv:26xx.xxxxx

The paper solves exactly the quadratic theory of the Goldstone boson $\pi_c$ coupled to two massive scalars $\sigma_{1,2}$ through a linear mixing $\lambda$ and a torsion $T$ (units $H=1$, sound speed 1):

$$
a^{-3}\mathcal L_2=\tfrac12\dot\pi_c^2+\tfrac12\dot\sigma_a^2-(\text{gradients})-\tfrac12 m^2_{ab}\sigma_a\sigma_b+\lambda\,\dot\pi_c\sigma_1+T\,(\dot\sigma_1\sigma_2-\dot\sigma_2\sigma_1).
$$

The main functions take these five parameters in this order: `m2_11, m2_22, m2_12, lam, T` (masses in units of $H^2$, mixing and torsion in units of $H$).

## Contents

| File | What it does | Paper |
|---|---|---|
| `power_spectrum_series.py` | Exact power spectrum $\mathcal P_\zeta/\mathcal P_{\zeta,0}$ from two convergent series | Sec. III C, App. A |
| `TorsionShapes.py` | Exact tree-level bispectra: full shapes of all twelve cubic interactions, squeezed limit as a sum of quasi-normal modes, weak-mixing closed forms | Sec. V |
| `Theory.py`, `Solver.py`, `Parameters.py` | [CosmoFlow](https://github.com/deniswerth/CosmoFlow) adapted to this theory, used as an independent numerical check | Figs. 1, 2, 4 |
| `Numerics three-field.ipynb` | Computes the data and draws every figure of the paper | all figures |
| `TorsionShapes_tutorial.ipynb` | Step-by-step introduction to `TorsionShapes.py` | — |
| `*.npz`, `*.csv` | Data behind the figures | |
| `*.pdf` | The figures | |

## Figures

Expensive cells save their data, and the plotting cells read it back, so each figure can be redrawn without recomputing.

| Figure | File | Data | Notebook section |
|---|---|---|---|
| 1 | `PS_vs_torsion.pdf` | `P_vs_T.npz`, `P_vs_T_CosmoFlow.npz` | Figure: power spectrum against torsion |
| 2 | `PS_vs_mixing.pdf` | `P_vs_lam.npz`, `P_vs_lam_CosmoFlow.npz` | Figure: power spectrum against mixing |
| 3 | `PS_vs_mixing_wm.pdf` | `P_vs_lam_wm.npz` | Power spectrum at weak mixing |
| 4 | `fig_cosmoflow_check_m11-4_m22-2_m12-0.5_lam-1_T-1.pdf` | `cosmoflow_check_m11-4_m22-2_m12-0.5_lam-1_T-1_DN-6.csv` | Figure: Squeezed limit comparison with CosmoFlow |
| 5 | `Full_shape_zero_torsion.pdf`, `Full_shape_with_torsion.pdf` | computed in the notebook (a few seconds) | Full Bispectrum Shape |
| 6 | `Collider_vs_torsion.pdf` | `collider_vs_T.npz` | Cosmological Collider Signals |

`fig_cosmoflow_check_m11-4_m22-4_m12-0_lam-1_T-1.pdf` is the same CosmoFlow check for an isotropic mass matrix. The CosmoFlow cells are by far the slowest; the rest runs in seconds to a few minutes.

## Quick start

```python
import numpy as np
from power_spectrum_series import power_spectrum
import TorsionShapes as TS

# power spectrum, P_zeta / P_zeta,0
power_spectrum(m2_11=2.5, m2_22=2.5, m2_12=0.0, lam=1.0, T=0.7)        # 1.5836151388381148

# bispectrum of the interaction pidot_c^2 sigma_1 on isosceles triangles k1 = k2 = 1, k3 = r
tab = TS.build_kernel_table(4.0, 2.0, 0.5, 1.0, 1.0)                     # once per parameter point, ~0.5 s
r = np.geomspace(1e-3, 1, 100)
S = TS.shape(('pd', 'pd', 's1'), np.ones_like(r), np.ones_like(r), r, tab)

# squeezed limit and its clocks (amplitude, frequency, phase)
sq = TS.squeezed(('pd', 'pd', 's1'), tab, n_desc=4, m_analytic=10)
TS.clocks(sq)
```

`TS.shape` returns the reduced shape $\hat S = 2\pi\Delta_\zeta S/g$ of the paper. Interactions are written as tuples of legs: `'pd'` for $\dot\pi_c$, `'s1'`, `'s2'` for $\sigma_{1,2}$, and `('grad', 's1')` for $(\partial_i\pi_c)^2\sigma_1/a^2$. The docstrings of both modules list all public functions.

## Requirements

Python 3.9 or later with `numpy`, `scipy`, `mpmath` and `matplotlib`. The notebook also uses `pandas`, `joblib` and `tqdm`, and draws its labels with LaTeX (`usetex=True`).

```bash
pip install numpy scipy mpmath matplotlib pandas joblib tqdm
```

## Citation

If you use this code, please cite the paper:

```bibtex
@article{Christodoulidis:2026xxx,
    author = "Christodoulidis, Perseas and Gong, Jinn-Ouk and Sfakianakis, Evangelos I. and Werth, Denis",
    title = "{Twisting the Cosmological Collider: Exact Three-Field Solutions with Torsion}",
    eprint = "26xx.xxxxx",
    archivePrefix = "arXiv",
    year = "2026"
}
```

and, for the numerical checks, CosmoFlow ([arXiv:2402.03693](https://arxiv.org/abs/2402.03693)).

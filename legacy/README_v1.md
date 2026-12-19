# Koopman Semiflows

This repository contains the notebook with the numerical experiments of the paper *Floquet Asymptotics and Koopman Amplitudes for Attracting Periodic Orbits in Parabolic Semiflows*. The implementation uses only forward-time evolution.

## Model

The notebook uses a diffusive Stuart--Landau oscillator with homogeneous Neumann boundary conditions:

$$
\partial_t W
= d\,\partial_{xx}W + (1-|W|^2)W + i\omega_0W,
\qquad x\in(0,L).
$$

Calculations are carried out in a co-rotating frame using a cosine pseudospectral discretization and Strang splitting.

## Repository contents

- `experiments.ipynb` — the notebook. It contains the explanations, the computation cells, the numerical tables, the figures with their captions, and the discussion of the five experiments.
- `figures/` — PDF and PNG figures produced by the notebook. The PDF files are the figures of the paper.
- `results/` — CSV tables produced by the notebook.
- `NUMERICAL_ASSESSMENT.md` — a summary of the five experiments and of what each of them tests.

## Experiments

1. Floquet spectrum and the simple slowest transverse multiplier.
2. Convergence of the return iteration for the eigenfunction on the section.
3. Derivative of the amplitude along the periodic orbit and the adjoint Floquet covector.
4. Independence of the amplitude from the chosen future return and from the chosen entry time.
5. Leading Floquet term of the solution and decay rate of the remainder.

## Requirements

The notebook requires Python 3 with NumPy, SciPy, pandas, Matplotlib, and Jupyter/IPython. A minimal installation is:

```bash
python -m pip install numpy scipy pandas matplotlib ipython jupyter
```

## Running the notebook

1. Create and activate a Python environment with the requirements above.
2. Start Jupyter Lab or Jupyter Notebook from the repository root.
3. Open `experiments.ipynb` and run all cells from top to bottom.

The notebook regenerates the figures and CSV tables in the repository-relative `figures/` and `results/` directories.

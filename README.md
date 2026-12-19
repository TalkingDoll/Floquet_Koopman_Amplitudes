# Koopman Semiflows

Code and Jupyter notebooks for the paper

> Y. Xu, *Koopman Amplitudes and Floquet Asymptotics of Oscillatory Reaction–Diffusion Patterns*.

The notebooks reproduce every figure and table of the paper from the data in `data/` (see [Data](#data)). All computations use evolution in positive time only; the adjoint (sensitivity) data are obtained from the stored step Jacobians along the periodic orbit, without backward integration of the nonlinear equation.

## Models and cases

Three classic reaction–diffusion systems with no-flux boundary conditions. The paper shows them on **rectangles**, one example per model: **SL** ($\pi\times2$, case `SL-2D`), **FHN** (oscillating stripe, $80\times13.3$, case `FHN-II-2D`) and **Bruss ($9\times6$)** (case `Bruss-I-2D`). The Brusselator on the larger rectangle $20\times13$ (case `Bruss-II-2D`) has another slowest mode and the remainder in the other regime; it is the subject of one subsection and of Fig. 9, together with the lateral instability of the FHN stripe. All periodic orbits are independent of $y$, so the code computes them on the interval and lifts the Floquet data to the rectangle (`src/models2d.py`); the multipliers that vary along $y$ come from the blocks $\cos(l\pi y/L_y)$ of the monodromy matrix. All initial states depend on $x$ and $y$ and are evolved by the two-dimensional scheme.

The same examples on the interval (cases `SL`, `FHN-II`, `Bruss-I`, `Bruss-II`, and `FHN-I`, the FitzHugh–Nagumo spot at $\epsilon=0.0295$, where the two slowest rates are close) are kept in the notebooks, in the sections before the rectangle section of each notebook ("On the rectangle", "The oscillating stripe", "On rectangles"); they are not in the paper.

| Case (code) | In the paper | Model | Parameters | Slowest transverse mode | Remainder regime |
|---|---|---|---|---|---|
| SL-2D | SL ($\pi\times2$) | diffusive Stuart–Landau, $\partial_tW=d\Delta W+(1-\lvert W\rvert^2)W+i\omega_0W$ | $L_x=\pi$, $L_y=2$, $d=0.12$, $\omega_0=1$ | phase diffusion $(1,0)$, $a=0.4705$ | $\rho_f=0.1556$ (phase mode $(0,1)$) $<a^2$ |
| FHN-II-2D | FHN ($80\times13.3$) | FitzHugh–Nagumo oscillating spot of Nakao, Yanagita, Kawamura (2014), a stripe on the rectangle | $L_x=80$, $L_y=13.3$, $\epsilon=0.0303$ | breathing, $a=0.7769$ | $\rho_f=0.5289$ (lateral mode $l=1$) $<a^2$ |
| Bruss-I-2D | Bruss ($9\times6$) | Brusselator | $A=1$, $B=2.15$, $D_u=1$, $D_v=2$, $9\times6$ | amplitude relaxation $(0,0)$, $a=0.3833$ | $\rho_f=0.2184$ (phase mode $(1,0)$) $>a^2$ |
| Bruss-II-2D | Bruss ($20\times13$) (Fig. 9) | same | $20\times13$ | phase diffusion $(1,0)$, $a=0.7763$ | $\rho_f=0.5356$ (phase mode $(0,1)$) $<a^2$ |

The FHN stripe is laterally unstable for $L_y$ between 13.98 and 66 (largest multiplier of the block $\cos(\xi_y y)$ above one for wavenumbers $0.048<\xi_y<0.225$ along $y$; column `q` of `FHN-II-2D_transverse_scan.csv`), hence the narrow rectangle.

Discretization: cosine pseudospectral method (DCT-I, $(N_x+1)\times(N_y+1)$ points), ETDRK4 time stepping (Cox–Matthews, Kassam–Trefethen) with exact first and second derivatives of the step map, Newton shooting for the periodic orbit.

## Repository layout

```
1_stuart_landau.ipynb     SL: exact spectral data, all tests E1-E8, phase-free mean-field ratio, independent checks;
                          section "On the rectangle": SL-2D
2_fitzhugh_nagumo.ipynb   FHN-I ($\epsilon=0.0295$) and FHN-II ($\epsilon=0.0303$): oscillating spot, breathing mode, both remainder regimes;
                          section "The oscillating stripe": FHN-II-2D, lateral instability, lateral Floquet vector
3_brusselator.ipynb       Bruss-I and Bruss-II: phase diffusion vs amplitude relaxation, ODE cross-check;
                          section "On rectangles": Bruss-I-2D, Bruss-II-2D, slowest mode over (Lx, Ly);
                          last section: the tables and the nine figures of the paper
src/                      models, Floquet data, phase/amplitude estimators, experiments, checks, plotting;
                          models2d.py: the rectangle (tensor extension of the orbit data, blocks l of the monodromy);
                          paper.py, tables.py, compose.py: tables and figures of the paper
scripts/run2d.py          parallel runs on the rectangle, one process per job:
                          python scripts/run2d.py FHN-II-2D:E2 FHN-II-2D:E3 FHN-II-2D:E5 FHN-II-2D:E7
                          (res:CASE: resolution in y; rxk:CASE:NX:K: resolution in x and t)
scripts/checks2d.py       independent checks on the rectangle (SL Strang splitting, Bruss kinetics ODE)
scripts/rerun_e6.py       E6 only, with the stored amplitudes of a case
scripts/rerun_e4.py       E4 only, with the stored amplitudes of a case:  python scripts/rerun_e4.py Bruss-II-2D
scripts/lateral_e6.py      FHN stripe: E6 for the four states with a stronger lateral part (l = 1):  python scripts/lateral_e6.py 2 near_cycle moderate farther far; python scripts/lateral_e6.py --collect 2
scripts/run_case.py       batch run of all experiments of one case:  python scripts/run_case.py FHN-II
scripts/run_checks.py     resolution studies and independent checks on the interval:  python scripts/run_checks.py sl_exact
figures/                  figure_N_<name>.pdf: the nine figures of the paper, one file each (with .png previews);
                          the other files are the single panels (PDF/PNG) written by the notebooks
tables/                   the rows of Tables 1-4 of the paper in LaTeX, rebuilt from data/results/ (src/tables.py);
                          the paper has these rows typed in its own source and does not read the files
scripts/data_manifest.py  checksums of the data folder (compare with, or write, data/MANIFEST.sha256)
data/                     the data behind the figures and tables; not in git except data/seeds/ (see the section Data)
data/results/             CSV/NPZ result tables written by the notebooks and scripts;
                          data/results/res2d/: resolution runs in x and t on the rectangle;
                          data/results/lateral/: FHN states with a stronger lateral part
data/orbits/              periodic orbits with their Floquet and adjoint data (FHN files ~50 MB each)
data/seeds/               initial guesses for the FHN periodic orbits (in git)
legacy/                   the notebook, figures and tables of the earlier version (SL only, Strang splitting)
```

## Data

Everything the figures and tables of the paper are built from lies in the folder `data/`: the result tables of all experiments (`data/results/`, about 40 MB), the periodic orbits with their Floquet and adjoint data (`data/orbits/`) and the initial guesses for the FHN orbits (`data/seeds/`). The folder is not part of the git repository, except for the small `data/seeds/`. It is distributed as one archive:

> **Data archive:** <https://drive.google.com/drive/folders/1o7GqBxDmKxRsni2N8XDme_4ajVF9dCrQ?usp=sharing> (Google Drive, 204 files, 89 MB)
>
> SHA-256 of `data/MANIFEST.sha256`: `574f850c7874463c9130427f96c64eda7a8ab53eb1a8e4f835b7de87b9b936a7`

Download the folder (Google Drive packs it into a zip file) and place its content in the root of the repository, so that `data/results/`, `data/orbits/`, `data/seeds/` and `data/MANIFEST.sha256` exist. Then check it with

```bash
python scripts/data_manifest.py     # compares every file in data/ with data/MANIFEST.sha256
```

The script prints the SHA-256 of the manifest itself, which must equal the value above.

With this data `python src/paper.py` computes nothing anew and gives the tables and the nine figures of the paper exactly. The notebooks load the stored tables and orbits as well; they recompute only a few fields that are plotted directly (space-time plots, initial states) and the orbit of the interval case FHN-I, which is not in the paper (about three minutes). Without the archive everything is recomputed from the seeds (see Running). A recomputation on another machine or with other library versions agrees with the stored data up to rounding errors. These are amplified in the quantities near the numerical floor, so a fit window that ends at the floor can gain or lose a point, which changes that fitted factor in its third or fourth digit. For the numbers of the paper use the archive.

## Running

```bash
python -m pip install -r requirements.txt
python scripts/data_manifest.py   # after unpacking the data archive into data/
jupyter lab            # then run 1_..., 2_..., 3_... in this order
python src/paper.py    # optional: rebuild the tables and figures of the paper from data/results/
```

The notebooks use the stored tables in `data/results/` and the orbit data in `data/orbits/` when they are present. If the orbit data are missing they are rebuilt first (a few seconds for SL and Bruss, about three minutes per FHN case, longer for the multipliers of the lateral blocks of the FHN stripe). To recompute the experiments of a case, delete its files in `data/results/` or call `ensure_case(case, recompute=True)` in the notebook. On the interval a complete recomputation takes about 5 minutes for SL and Bruss-I, 10 minutes for Bruss-II and 30–45 minutes for each FHN case on one core. On the rectangle it takes about 10 minutes for SL-2D and Bruss-I-2D and half an hour for Bruss-II-2D; FHN-II-2D needs about 3.5 hours with `scripts/run2d.py` on four cores (about 1.6 GB of memory per process), and its resolution runs another 2–3 hours. Environment variables `KOOP_RESULTS`, `KOOP_DATA` and `KOOP_SEEDS` override the default folders.

## What is tested

| Test | Statement of the paper | Observable |
|---|---|---|
| E1 | Floquet spectrum, dominant multiplier | multipliers of the discrete monodromy matrix |
| E2 | phase estimators, rates $a^n$ and $a^{2n}$ | phase from probe-section crossing times and from the linear isochron |
| E3 | return iteration on the isochron, rate $a^m$ ($a^{2m}$ for odd seeds) | Cauchy differences for a linear and a quadratic seed |
| E3S | amplitude from actual return times to any section | error after $m$ crossings of a probe section |
| E4 | Koopman relation $\psi(\Phi^s u)=e^{\lambda_\star s}\psi(u)$ | independent computations at shifted states |
| E5 | gradient of $\psi$ on the orbit is the adjoint Floquet covector | centred finite differences of the full construction |
| E6 | Floquet expansion, remainder $\max\{\rho_f,a^2\}$; second-order term $\psi^2 w$; inversion formula | $H^1$ norms of deviation and remainders |
| E7 | equal phase: equal amplitude iff distance $o(a^{t/T})$ | distance of two solutions with equal phase |
| E8 | mean-field observable records $\psi^2$ | scaled mean deviation; phase-free ratio $(1-\lvert M\rvert)/\lvert C_1\rvert^2$ in SL |

The reference amplitude of a state is the limit of the linear-seed return iteration after removal of its leading geometric term (see `koopman.extrapolated_limit`); the limit obtained from the quadratic seed agrees with it to $10^{-10}$ (SL, Bruss-II) and $10^{-8}$ (FHN, Bruss-I). Decay factors are fitted automatically over the geometric range above the numerical floor (`koopman.decay_window`).

## Outcome

In the three examples of the paper (rectangles) there are 97 fitted decay factors with a prediction; 80 agree with it to within 1 % and 94 to within 5 % (SL 33/30/31, FHN 34/26/33, Bruss ($9\times6$) 30/24/30). For Bruss ($20\times13$) the numbers are 34, 30 and 33. `data/results/table2_rates_per_state.csv` lists every fitted factor, and the last section of `3_brusselator.ipynb` prints these counts. Where a fitted factor differs from the prediction, the reason is known:

- **FHN, remainder after the second-order term.** In the initial states of the other experiments the lateral mode $l=1$ is excited weakly, so this remainder decays at $a^3=0.469$ until the numerical floor; the $l=1$ part decays at exactly 0.5289 per period but stays below the $a^3$ part. The factor of this remainder therefore comes from the same four states with a stronger lateral part, $2F_s(x)\cos(\pi y/L_y)$ with $F_s$ the Floquet vector of the block $l=1$ (`scripts/lateral_e6.py`, `data/results/lateral/`, last section of `2_fitzhugh_nagumo.ipynb`): 0.512–0.530 against $\rho_f=0.5289$.
- **FHN, amplitude from return times (E3S) and the near state in E3.** The fit window lies before the asymptotic range, because the next term decays only by the factor $a=0.78$ relative to the leading one; the late ratios of successive errors approach $a$.
- **Near states.** Their amplitude is small, so the slowest part of an error is weakly excited and a faster mode dominates until the numerical floor is reached (SL: remainder, Bruss ($20\times13$): linear seed, where the ratios are 0.599–0.603 for $m=18$–$23$, after the fit window).
- **Few points above the floor.** The linear-isochron phase of SL and Bruss ($9\times6$) converges so fast ($a^6$ and $a^2$ with $a=0.47$, $0.38$) that only three points are fitted; in Bruss ($20\times13$, far state) the fit window ends at a sign change of the error (ratios 0.6025–0.6027 for $n=18$–$38$).
- **Symmetries.** In SL the linear-isochron phase converges at $a^6$ and the linear seed and the return-time amplitude at $a^2$; in Bruss ($20\times13$) the linear seed converges at $a^2$. These rates are faster than the general bounds and are derived in the appendix of the paper; the predictions in Table 3 of the paper include them.

The second-order term $w$ does not depend on $y$; the $y$-mean of the scaled remainder $e^{-2\lambda_\star t}R(t)/\psi^2$ agrees with $w$ to about $10^{-4}$ (SL, Bruss ($20\times13$)) and $10^{-3}$ (FHN), column `w_ymean_err` of `data/results/<case>_E6_expansion.csv`.

On the interval (not in the paper) the corresponding numbers are 98, 89 and 95 for SL, FHN and Bruss ($L=9$), and 34, 31, 33 for Bruss ($L=20$); for FHN-I, where $a=0.642$ and $\lvert\mu_3\rvert=0.566$ are close, 16 of 29 factors are within 1 %.

Accuracy of the discretization on the rectangles (Table 4 of the paper; `data/results/res2d/`, `data/results/<case>_resolution_y.csv`, the resolution cells of the notebooks): the time stepping is of fourth order, halving $K$ changes $T$ and $\mu_\star$ 13 to 17 times as much as doubling it. In SL and the Brusselator the orbit is uniform, so $T$ and the multipliers do not depend on $N_x$, and the amplitudes change by less than $6\times10^{-9}$ when $N_x$ or $K$ is halved or doubled. In FHN the spatial error of $T$ and $\mu_\star$ decreases like $N_x^{-2}$, because the even extension of the heterogeneity $\beta(x)$ has a kink at the boundary; the amplitudes change by $0.7$–$1.3\times10^{-5}$ (relative) from $N_x=256$ to $320$ and by $1.3$–$4.5\times10^{-5}$ when $K$ is doubled, so they are accurate to about $10^{-4}$. Refining the grid in $y$ ($N_y\to1.5N_y,\,2N_y$) changes them by at most $3.4\times10^{-8}$. Independent checks on the rectangle (`scripts/checks2d.py`): SL against a Strang-splitting code with Richardson extrapolation ($4\times10^{-10}$), and uniform states of the Brusselator against the kinetics ODE ($2\times10^{-7}$–$10^{-6}$, the floor of the ODE computation). On the interval: SL against exact values and the earlier Strang code (notebook 1), the Brusselator against the mode-wise linearized kinetics (notebook 3).

## Figures and tables of the paper

Every figure of the paper has three panels in a row. In Figs. 2–6 and 8 there is one panel per example (SL, FHN, Bruss); Figs. 1 and 9 have two rows.

| Paper | File | Notebook of the data |
|---|---|---|
| Fig. 1 (initial states on the rectangles, FHN stripe, spectra with the $y$-modes, FHN Floquet vector and sensitivity) | `figure_1_examples` | 1, 2, 3 |
| Fig. 2 (phase estimators, E2) | `figure_2_phase` | 1, 2, 3 |
| Fig. 3 (return iteration, E3) | `figure_3_amplitude` | 1, 2, 3 |
| Fig. 4 (amplitude from actual return times, E3S) | `figure_4_section` | 1, 2, 3 |
| Fig. 5 (Floquet expansion, E6) | `figure_5_expansion` | 1, 2, 3 |
| Fig. 6 (inversion formula, E6) | `figure_6_inversion` | 1, 2, 3 |
| Fig. 7 (second-order term from the $y$-mean of the remainder, mean-field ratio; SL and FHN) | `figure_7_second_order` | 1, 2 |
| Fig. 8 (equal phase and amplitude, E7) | `figure_8_corollary` | 1, 2, 3 |
| Fig. 9 (slowest mode of the Brusselator over $(L_x,L_y)$; lateral instability of the FHN stripe and its $l=1$ Floquet vector; expansion and mean-field test for Bruss ($20\times13$); $y$-dependent part of the remainder in FHN) | `figure_9_domain_size` | 2, 3 |
| Tables 1–4 (examples, initial states, rates, accuracy) | `tables/cases.tex`, `states.tex`, `rates.tex`, `accuracy.tex` (the same rows are typed in the source of the paper) | 1, 2, 3 |

Notebooks 1–3 compute or load the data (`data/results/`) and show each panel on its own. Each of them ends by calling `src/paper.py`, which rebuilds the tables and the nine figures from the result files of all cases; `3_brusselator.ipynb` displays them. Each figure is drawn as one matplotlib figure exactly as wide as the text of the paper (6.27 in, A4 with 1 in margins), so that it is included without scaling. The paper includes the nine files `figures/figure_1_examples.pdf` to `figures/figure_9_domain_size.pdf` and no other file of this repository. Its Tables 1–4 are typed in its own source; the four files in `tables/` hold the same rows, rebuilt from `data/results/`, so that every table entry can be compared with the data. The other files of `figures/` are the single panels shown in the notebooks, among them those of the cases on the interval.

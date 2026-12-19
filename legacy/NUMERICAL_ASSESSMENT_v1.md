# Assessment of the numerical experiments

This note summarizes the five experiments of `experiments.ipynb` and states what each of them tests. All numbers are taken from the tables in `results/`. The discretization is the one of the notebook: 65 cosine collocation points, exact reaction and diffusion substeps combined by Strang splitting, and 300 steps per period.

## Overall conclusion

The five experiments agree with the statements of the paper for the diffusive Stuart--Landau equation. The computations follow the construction of the paper:

$$
\text{Floquet mode}
\longrightarrow
\chi_m
\longrightarrow
\psi_m
\longrightarrow
D\psi_m
\longrightarrow
\text{leading Floquet term of the solution}.
$$

Experiments 1--4 concern the construction of the amplitude from evolution in positive time. Experiment 5 tests the expansion of the solution itself, which is the second main result of the paper.

The example is deliberately simple. In the co-rotating frame the periodic orbit is an equilibrium and the Floquet spectrum is explicit. This makes the example suitable for checking the formulas. It does not probe time-dependent or nonnormal Floquet geometry.

## Summary

| Experiment | Statement tested | Outcome |
|---|---|---|
| 1. Floquet spectrum | spectral assumptions and the simple slowest transverse multiplier | errors of the phase exponents below $8\times10^{-10}$; largest displayed error about $2.01\times10^{-4}$, for the fastest radial mode |
| 2. Section eigenfunction | $\chi_m\to\chi$ with $\chi\circ P=\mu_\star\chi$ | relative differences at depth 10 between $2.81\times10^{-10}$ and $4.75\times10^{-9}$; reduction factor close to $\mu_\star^2\approx0.22136$ |
| 3. Derivative along the orbit | $D\psi$ on the orbit is the adjoint Floquet covector | error of the unit response $8.07\times10^{-9}$; all other responses of order $10^{-14}$ or smaller |
| 4a. Choice of the future return | the amplitude does not depend on the section hit that is used | discrepancies at depth 8 between $1.15\times10^{-10}$ and $1.19\times10^{-8}$; reduction factor $0.22136$ |
| 4b. Choice of the entry time | the amplitude does not depend on the entry time | discrepancies at depth 8 of $3.77\times10^{-9}$ and $4.60\times10^{-9}$ for the later section crossings; reduction factor $0.22136$ |
| 5. Leading Floquet term | the solution equals the leading Floquet term up to a remainder of order $\mu_\star^{2t/T}$ | fitted factors per period $0.47049$ for the deviation and $0.22136$ for the remainder; scaled radial mean within $5\times10^{-6}$ of its limit at $t=10T$ |

## Experiment 1: Floquet spectrum

### Statement tested

The paper assumes a spectrally stable periodic orbit and, for the amplitude, a simple transverse Floquet multiplier that is strictly larger in modulus than the rest of the transverse spectrum. For the example,

$$
\lambda_\star=-d\left(\frac{\pi}{L}\right)^2=-0.12,
\qquad
\mu_\star=e^{\lambda_\star T}\approx0.47048922.
$$

### Outcome

The one-period map is applied to small modal perturbations. The computed exponents of the neutral mode and of the first three nonconstant phase modes differ from the exact values by less than $8\times10^{-10}$. The largest displayed error, about $2.01\times10^{-4}$, occurs for the fastest radial mode shown. Its multiplier after one period is about $3.94\times10^{-9}$, and an exponent recovered from such a small multiplier is sensitive to the finite-difference and time-integration errors.

### Assessment

The experiment confirms the neutral phase exponent, the stability of all transverse modes, and the simplicity and isolation of $\lambda_\star=-0.12$. It verifies the assumptions of the theorems for the example and no statement beyond them.

## Experiment 2: Eigenfunction on the section

### Statement tested

On the phase section the eigenfunction is the limit of the return iteration

$$
\chi_m(z)=\mu_\star^{-m}p(P^mz),
\qquad
\chi(Pz)=\mu_\star\chi(z).
$$

### Outcome

With the value after twelve returns as reference, the relative differences are as follows.

| Initial state | Depth 0 | Depth 10 |
|---|---:|---:|
| Near cycle | $2.77\times10^{-2}$ | $2.81\times10^{-10}$ |
| Moderate | $5.61\times10^{-2}$ | $1.66\times10^{-9}$ |
| Farther in basin | $9.36\times10^{-2}$ | $4.75\times10^{-9}$ |

The reduction factor per return is close to $0.22136=\mu_\star^2$ for all three states. The last ratios are slightly smaller because the reference depth is finite.

### Assessment

For general seeds the paper proves the factor $\mu_\star$. The factor $\mu_\star^2$ observed here is explained by the conjugation symmetry of the equation and by the fact that the other transverse multipliers are below $\mu_\star^2$ (the lemma on odd seeds in the appendix of the paper). The comparison is made with a value at a larger return depth and at the same discretization. It therefore measures the convergence of the return iteration and not the discretization error.

## Experiment 3: Derivative along the periodic orbit

### Statement tested

Along the periodic orbit the derivative of the amplitude is the adjoint Floquet covector of the slow multiplier. With the normalization of the paper, the derivative in the first imaginary cosine direction is one, and the derivatives in the radial directions and in the faster phase directions vanish.

### Outcome

Centered finite differences give the value $0.9999999919$ in the first imaginary cosine direction, with absolute error $8.07\times10^{-9}$. All other displayed responses are of order $10^{-14}$ or smaller.

### Assessment

The experiment confirms the normalization and the identification of the differential with the adjoint Floquet covector. The seed is aligned with the slow mode by construction, so this is a check of consistency and of the implementation.

## Experiment 4a: Choice of the future return

### Statement tested

The formula that extends the eigenfunction from the section to continuous time does not depend on the section hit that is used:

$$
\psi^{[j]}(W)
=
 e^{-\lambda_\star(\tau(W)+jT)}
 \chi\!\left(\Phi^{\tau(W)+jT}W\right),
\qquad j=0,1,2.
$$

For the finite-return approximation $\chi_m$ the discrepancy tends to zero as $m$ increases.

### Outcome

| Initial state | Depth 0 | Depth 8 | Median reduction factor |
|---|---:|---:|---:|
| Near cycle | $2.0042\times10^{-5}$ | $1.1487\times10^{-10}$ | $0.22136$ |
| Moderate | $3.5525\times10^{-4}$ | $2.0263\times10^{-9}$ | $0.22136$ |
| Farther in basin | $2.0982\times10^{-3}$ | $1.1915\times10^{-8}$ | $0.22136$ |

### Assessment

The discrepancy between two choices of the return is a difference of finite-return approximations of the same section eigenfunction. It therefore decays at the rate of Experiment 2, and the computed factors agree with this.

## Experiment 4b: Choice of the entry time

### Statement tested

For a trajectory that enters a neighborhood of the periodic orbit at the time $t_{\mathrm{ent}}$, the value

$$
G_m(s)
=
 e^{-\lambda_\star(t_{\mathrm{ent}}+s)}
 \psi_m\!\left(\Phi^{t_{\mathrm{ent}}+s}W_0\right)
$$

converges, as $m$ increases, to a limit that does not depend on $s\ge0$.

### Setup

The neighborhood is $d_\Gamma(Z)\le0.14$. The first sampled entry is at $t_{\mathrm{ent}}/T\approx1.010$ with $d_\Gamma\approx0.139198$. The shifts $s=0.40T$, $1.20T$ and $2.15T$ are compared with $s=0$.

### Outcome

| Shift $s$ | Depth 0 | Depth 8 | Median reduction factor |
|---|---:|---:|---:|
| $0.40T$ | $1.56\times10^{-16}$ | $5.58\times10^{-15}$ | rounding level |
| $1.20T$ | $6.52\times10^{-4}$ | $3.77\times10^{-9}$ | $0.22136$ |
| $2.15T$ | $7.97\times10^{-4}$ | $4.60\times10^{-9}$ | $0.22136$ |

The shift $0.40T$ has the same next section crossing as the first entry, so the two values agree at every depth up to rounding. The two later shifts use later section crossings and converge to the same value at the rate of Experiment 2.

### Assessment

The experiment confirms that the amplitude on the basin does not depend on the entry time. Only positive times are used.

## Experiment 5: Leading Floquet term of the solution

### Statement tested

For a phase-zero state $Z_0$ in co-rotating coordinates, the expansion theorem of the paper gives

$$
Z(t)-1=e^{\lambda_\star t}\psi(Z_0)\,i\cos\!\left(\frac{\pi x}{L}\right)+O\!\left(a^{2t/T}\right),
\qquad a=\mu_\star,
$$

in $H^1(0,L)$. The rate $a^2$ is admissible because the other transverse multipliers are below $a^2$. The real part $U=\operatorname{Re}(Z-1)$ belongs to the remainder, and its spatial mean satisfies

$$
e^{-2\lambda_\star t}\langle U\rangle\longrightarrow-\frac{\psi(Z_0)^2}{4(1+\lambda_\star)} .
$$

Since the $H^1$ norm of the remainder is at least $\sqrt{L}\,|\langle U\rangle|$, the remainder is of the exact order $a^{2t/T}$ whenever $\psi(Z_0)\ne0$.

### Outcome

The amplitude is evaluated as $\psi_h=\chi_{14}(Z_0)$. The states are sampled at intervals of $T/20$, and the factors per period are fitted over $4\le t/T\le10$.

| Initial state | $\psi_h$ | Deviation factor | Remainder factor | Scaled mean at $t=10T$ |
|---|---:|---:|---:|---:|
| Near cycle | $0.07784551$ | $0.4704893$ | $0.2213601$ | $0.2840868$ |
| Moderate | $0.18937802$ | $0.4704895$ | $0.2213602$ | $0.2840886$ |
| Farther in basin | $0.32004751$ | $0.4704899$ | $0.2213604$ | $0.2840889$ |

The exact values are $a\approx0.4704892$, $a^2\approx0.2213601$ and $1/(4(1+\lambda_\star))\approx0.2840909$. The scaled means at $t=10T$ differ from the limit by $4.15\times10^{-6}$, $2.28\times10^{-6}$ and $2.04\times10^{-6}$.

### Assessment

This experiment tests the solution of the equation directly. Experiments 2--4 test the consistency of the construction of the amplitude, whereas here the amplitude is compared with the decay of the state itself, in the norm of the phase space. The fitted factors agree with $a$ and $a^2$ to within $10^{-6}$.

The differences at $t=10T$ in the last column are specific to this discretization. At that time the factor $e^{-2\lambda_\star t}$ is about $3.5\times10^{6}$, so the difference includes the amplified time-discretization and rounding errors of $\langle U\rangle$.

## Common reduction factor in Experiments 2 and 4

The factor $0.22136$ appears in the convergence of $\chi_m$ in Experiment 2 and in both parts of Experiment 4. This is expected. Both discrepancies of Experiment 4 are differences of finite-return approximations of the same section eigenfunction, so they inherit the rate of the return iteration.

## What the experiments do not show

The following statements of the paper are analytical and are not tested by the computations:

- uniqueness of the normalized eigenfunctional;
- regularity of the phase and of the amplitude on the basin;
- existence on the whole basin, as opposed to the sampled trajectories;
- the statements for a negative multiplier and for a complex conjugate pair, since the example has a positive real multiplier.

The initial states of Experiments 2--5 lie in a symmetry class in which the phase is known. This restriction is made to obtain a clean test and is not required by the theory.

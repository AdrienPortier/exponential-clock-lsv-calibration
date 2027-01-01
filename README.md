# Exact Calibration of Local-Stochastic Volatility Models for Every Correlation $\rho \in [-1, 1]$

**Adrien Portier** · Master's student in Actuarial Science, UCLouvain, Belgium

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/exponential-clock-lsv.pdf)
[![Hexagon](https://img.shields.io/badge/Hexagon-2612.13564v1-0d7a72.svg)](https://hexagonmath.org/2612.13564v1)
[![Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.25849085.svg)](https://doi.org/10.5281/zenodo.25849085)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0008--5975--0419-A6CE39.svg)](https://orcid.org/0009-0008-5975-0419)
[![Code license: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Paper license: CC BY 4.0](https://img.shields.io/badge/Paper_license-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

The [manuscript](paper/exponential-clock-lsv.pdf) ([Hexagon `2612.13564v1`](https://hexagonmath.org/2612.13564v1), Zenodo DOI [`10.5281/zenodo.25849085`](https://doi.org/10.5281/zenodo.25849085)) removes the $|\rho| \le 0.98$ correlation barrier of [*Constructive Existence of Calibrated Local-Stochastic Volatility Models*](https://hexagonmath.org/2612.13526v1) (Hexagon `2612.13526v1`, Zenodo [`10.5281/zenodo.25846192`](https://doi.org/10.5281/zenodo.25846192)). Replacing the deterministic sampling times of each volatility path by independent exponential clocks of mean step $h$ turns every Brownian increment $\Delta B_n^j$ into a centered Laplace variable—the exact limiting distribution of the implicit resolvent. The quantile coupling reaches every $\rho \in [-1, 1]$ without any singular scaling factor and without calling normal quantiles. This repository contains the [LaTeX source](paper/exponential-clock-lsv.tex), the verification scripts, and the EURO STOXX 50 market data.

## What is unlocked

[Table 1 of the paper (PDF, page 5)](paper/exponential-clock-lsv.pdf#page=5) contrasts the literature, Paper 1 ($|\rho| \le 0.98$), and this paper ($\rho \in [-1, 1]$):

| Volatility | Existence of a calibrated model | Exact calls and calibrated limits | Uniqueness | Leverage error bound |
| :--- | :--- | :--- | :--- | :--- |
| Heston | **This paper** ($\rho \in [-1,1]$). Paper 1: $\|\rho\| \le 0.98$. Literature ($\|\rho\| < 1$): Dufetelle (Feller); Liu, Dufetelle (no Feller). | **This paper** ($\rho \in [-1,1]$; unlocked: $\|\rho\| \in (0.98, 1]$). | Open | Open |
| SABR, 1-factor Bergomi | **This paper** ($\rho \in [-1,1]$). Paper 1: $\|\rho\| \le 0.98$. Literature ($\|\rho\| < 1$): Dufetelle, Liu. | **This paper** ($\rho \in [-1,1]$; unlocked: $\|\rho\| \in (0.98, 1]$). | Open | Open |
| Multi-factor Bergomi | **This paper** ($\rho \in [-1,1]$). Paper 1: $\|\rho\| \le 0.98$. Literature ($\|\rho\| < 1$): Liu. | **This paper** ($\rho \in [-1,1]$; unlocked: $\|\rho\| \in (0.98, 1]$). | Open | Open |
| Rough Bergomi | **This paper** ($\rho \in [-1,1]$). Paper 1: $\|\rho\| \le 0.98$. Literature ($\|\rho\| < 1$): Liu. | **This paper** ($\rho \in [-1,1]$; unlocked: $\|\rho\| \in (0.98, 1]$). | Open | Open |
| Capped, 1 factor | **This paper** ($\rho \in [-1,1]$). Paper 1: $\|\rho\| \le 0.98$. Literature ($\|\rho\| < 1$): Dufetelle, Rubtsov, Friz–Reisinger. | **This paper** ($\rho \in [-1,1]$). Friz–Reisinger: lattice, $\|\rho\| < 1$. | Known spot: Rubtsov (ratio $\le 27/4$); Paper 1 (flat at $t=0$). Random spot: Rubtsov. | Paper 1 ($\rho = 0$, regular start and model). |
| Capped, several factors | **This paper** ($\rho \in [-1,1]$). Paper 1: $\|\rho\| \le 0.98$. | **This paper** ($\rho \in [-1,1]$). | Each factor capped: Paper 1 with Rubtsov (regular start or flat at $t=0$). | Paper 1, as above. |
| Capped, rough | **This paper** ($\rho \in [-1,1]$). Paper 1: $\|\rho\| \le 0.98$. | **This paper** ($\rho \in [-1,1]$). | Open | Paper 1, as above. |

Uniqueness and leverage error bounds are unchanged by this paper.

## Numerical summary

- **One-step realized correlation** ($\sigma = 0.2$, $h = 0.02$, $401$ log-strikes, $M = 2 \times 10^5$): tracks the target linearly through $\rho = \pm 1$ (`-0.99715` at $\rho = -1$, `+0.99716` at $\rho = +1$).
- **EURO STOXX 50 calibration** ($8$ expiries, $105$ quotes, $52$ steps, $81$ strikes, $M = 200$, median of $3$ runs, $1$ thread):

| Model | Method | Factor + solver (s) | Solver (s) | Max call error | Raw IV RMS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Heston ($\rho=-0.8176$) | P1 `algorithm` | 9.70 | 9.69 | `1.1e-15` | 0.308 bp |
| Heston | P1 `fast version` | **2.75** | **2.74** | `1.2e-15` | 0.308 bp |
| Heston | P2 `exp-clock` | 3.49 | 3.48 | `1.4e-15` | 0.308 bp |
| Bergomi-1F ($\rho=-0.7$) | P1 `algorithm` | 9.27 | 9.26 | `1.3e-15` | 0.308 bp |
| Bergomi-1F | P1 `fast version` | **2.73** | **2.72** | `1.4e-15` | 0.308 bp |
| Bergomi-1F | P2 `exp-clock` | 3.39 | 3.38 | `1.4e-15` | 0.308 bp |
| Rough Bergomi ($\rho=-0.7$) | P1 `algorithm` | 9.89 | 9.88 | `1.3e-15` | 0.308 bp |
| Rough Bergomi | P1 `fast version` | **2.74** | **2.72** | `1.6e-15` | 0.308 bp |
| Rough Bergomi | P2 `exp-clock` | 4.39 | 3.76 | `1.4e-15` | 0.308 bp |

- **Tradeoff ($E_+$ leverage error):** Randomizing path clocks adds finite-step dispersion $\mathrm{Std}(\tau_n^j - t_n) = \sqrt{h t_n}$, so for $|\rho| \le 0.95$ the synchronized schemes of Paper 1 achieve smaller leverage error at fixed $(N, M)$ (e.g., `1.09–1.17%` vs `4.14–4.67%` on FR1 at $N=48$), while the exponential-clock algorithm removes the correlation cap and covers $|\rho| \in (0.98, 1]$.

## Reproduce the results

```bash
pip install -r code/requirements.txt
python code/check_exp_clock.py      # Tables 2 and 3 (correlation through rho = -1)
python code/benchmark_compare.py    # Table 4 (EURO STOXX 50 median-of-3 comparison)
```

- `paper/` — compiled manuscript PDF and LaTeX source (`pdflatex` twice, no external assets).
- `code/check_exp_clock.py` — standalone verification of one-step correlation and full EURO STOXX 50 calibration through $\rho = -1$.
- `code/benchmark_compare.py` — apples-to-apples timing comparison against Paper 1's `algorithm` and `fast_version`.
- `code/exact_calibration.py` — reference implementation from [Paper 1](https://github.com/AdrienPortier/constructive-existence-of-calibrated-local-stochastic-volatility-models).
- `data/eurostoxx50_2010-03-01.csv` — EURO STOXX 50 quotes from QuantLib (`data/QUANTLIB-LICENSE.txt`).

## Use of AI

This paper was written with extensive help from Gemini (Google), an AI tool. It assisted with the proofs, the programs and the text. The author directed the work and is responsible for its content. The author has checked and understood some parts of the paper, but not all of them. The paper has not been peer reviewed, and corrections are welcome as issues in this repository.

## Citation

```bibtex
@misc{portier2026exponentialclock,
  title  = {Exact Calibration of Local-Stochastic Volatility Models for Every Correlation $\rho \in [-1, 1]$},
  author = {Portier, Adrien},
  year   = {2026},
  note   = {Preprint, Hexagon 2612.13564v1},
  doi    = {10.5281/zenodo.25849085},
  url    = {https://hexagonmath.org/2612.13564v1}
}
```

## License

The paper is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the code under the [Apache License 2.0](LICENSE). The market quotes come from QuantLib and keep [their own license](data/QUANTLIB-LICENSE.txt).

# Dissipative Quantum Fourier Transform — code and data

Simulation code and data for the paper *Dissipative Quantum Fourier Transform*
(N. Samos Sáenz de Buruaga, K. Wold, J. Bréhier, S. Denisov, D. J. Luitz, K. Życzkowski, T. Prosen and P. Ribeiro).
It compares the standard QFT with the improved QFT (iQFT) of Prosen and Žnidarič [PRA 2001]
under static coherent noise and random dissipative (Kraus) noise.

## Authors

Code written mostly by **Kristian Wold**, together with **Nadir Samos Sáenz de Buruaga**,
and with the invaluable assistance of Claude Opus 5.5 (Anthropic), which helped write the code,
analysis notebooks and documentation. The authors reviewed the code and are responsible for it.

How to cite it: see `CITATION.cff`.

## Structure

```
src/                         simulation code
  quantum_gates.py           gates (H, controlled phase, iQFT gates R and G, SWAP)
  quantum_algorithms.py      QFT and iQFT as ordered gate lists (QFTPaper, IQFTPaper: circuits of the paper)
  noise_models.py            static/resampled GUE unitary noise, random Kraus maps, diluted channel
  quantum_tools.py           Haar states, fidelity, channel composition
  statevector.py             state-vector simulation at kappa = 0 (Figs. 4 and 5)
  experiments.py             simulation drivers for each figure
  chi.py                     exact coherent exponent chi(n), Eq. (chi_exact)
  quantum_style.py           figure style (colour-blind-safe palette, fixed margins)
Data/data_FigX/              raw data of Fig. X
Data/data_chi/               exact chi(n), n = 3..12
Figures/                     figures produced by the analysis notebook
Experiments_iQFTvsQFT.ipynb  generates the data of Figs. 2 and 3 (one section per figure)
run_fig4_static.py           generates Data/data_Fig4/static_fidelity_n*.pkl
run_fig5_static.py           generates Data/data_Fig5/static_fidelity_n*.pkl
run_chi_exact.py             generates Data/data_chi/chi_exact_n*.pkl (exact, parallel)
Analysis_iQFTvsQFT.ipynb     reads Data/ and produces Figures/ (one section per figure)
```

Fig. 1 (circuit diagrams) has no data.

## Usage

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute Analysis_iQFTvsQFT.ipynb   # figures from the stored data, ~1 min
```

The data are regenerated with `Experiments_iQFTvsQFT.ipynb` and the `run_*.py` scripts; existing files are skipped.
The exact $\chi(n)$ costs about $n^4 4^n$ operations: $n = 11$ takes about half an hour and $n = 12$ about four hours
on a desktop computer (see `run_chi_exact.py` for memory and parallelism).

## Model and notation

Every gate $U_t$ is followed by the noise, so that each step is the channel
$\Phi_t(\rho) = (1-\kappa)\, e^{-i\delta V}U_t\rho\, U_t^\dagger e^{i\delta V} + \kappa \sum_{\mu=1}^r K_{\mu,t} \rho K_{\mu,t}^\dagger$,
with $V$ drawn from the GUE and $\{K_{\mu,t}\}$ cut from an $rN\times rN$ Haar unitary.
The final bit-reversal SWAPs are noiseless. The fidelity is $\mathcal F = \langle\psi|\rho|\psi\rangle$,
averaged over Haar-random input states.

The data files of the paper store their parameters with the notation of the paper (`delta` = $\delta$, `kappa` = $\kappa$).
**Inside `src/`, `eps` is the coherent strength $\delta$ and `delta` is the dissipative weight $\kappa$.**

## Data of the paper

All files are pickled dictionaries that record their parameters, the noise model and the circuits (`QFTPaper/IQFTPaper`).

| Fig. | files | content |
|---|---|---|
| 2(a) | `data_Fig2/static_unitary_delta004.pkl` | static unitary noise, $\delta = 0.04$, $n = 3$–7 |
| 2(b) | `data_Fig2/uncorrelated_unitary_delta010.pkl` | unitary noise redrawn at each gate, $\delta = 0.1$ |
|      | `data_Fig2/kraus_{static,resampled}_kappa001.pkl` | Kraus noise, $r = 2$, $\kappa = 0.01$, fixed / redrawn at each gate |
| 3 | `data_Fig3/n4_delta{006,010,014}.pkl` | $n = 4$, $\delta \in \{0.06, 0.10, 0.14\}$, $\kappa \in [0, 0.02]$, $r = 2$, redrawn at each gate |
| 4 | `data_Fig4/static_fidelity_n{4..10}.pkl` | $\overline{\mathcal F_\delta}$ at $\kappa = 0$, $\delta \in [0.01, 0.1]$ (symbols) |
| 4, 5, Table 1 | `data_chi/chi_exact_all.pkl` | exact $(\chi_\mathrm{QFT}, \chi_\mathrm{iQFT})$ for $n = 3$–12 (lines, inset, table) |
| 5 | `data_Fig5/static_fidelity_n{5..8}.pkl` | simulated check points on the contours $\overline{\mathcal F} = 0.9$ |

## Older data (v5 of the manuscript)

`data_Fig2/v5/`, `data_Fig3/v5/`, `data_Fig4/new_delta_list*_noswapnoise.txt` and `data_Fig5/n*_contour_*_noswapnoise.pkl`
were produced with an earlier version of the model: iQFT with the $R_{ij}$ before the $G_{ij}$ (`IQFT` instead of `IQFTPaper`),
Kraus maps of rank 1 and, in Fig. 3, noisy SWAPs. They are kept for comparison: the notebooks show them in the sections
marked "v5", and they are not used in the figures of the paper.
`data_Fig4/chi_exact_paper_circuits.pkl` is an earlier copy of the exact $\chi$ for $n \leq 10$.

## History

This branch (`paper-dqft`) was cleaned from branch `Nadir` of
https://github.com/KristianWold/dissipative_qft (last commit before cleaning: `80b1863`),
which contains all exploratory notebooks, older data (including the local-noise studies) and their history.

# Dissipative Quantum Fourier Transform — code and data

Simulation code and data for the paper *Dissipative Quantum Fourier Transform*
(N. Samos Sáenz de Buruaga et al.). It compares the standard QFT with the improved QFT (iQFT)
of Prosen and Žnidarič [PRA 2001] under static coherent noise and random dissipative (Kraus) noise.

## Structure

```
src/                         simulation code
  quantum_gates.py           gates (H, controlled phase, iQFT gates R and G, SWAP)
  quantum_algorithms.py      QFT and iQFT as ordered gate lists
  noise_models.py            static/resampled GUE unitary noise, random Kraus maps, diluted channel
  quantum_tools.py           Haar states, fidelity, channel composition
  experiments.py             simulation drivers for each figure
Data/data_FigX/              raw data of Fig. X
Figures/                     figures produced by the analysis notebook
Experiments_iQFTvsQFT.ipynb  generates Data/ (one section per figure)
Analysis_iQFTvsQFT.ipynb     reads Data/ and produces Figures/ (one section per figure)
```

Fig. 1 (circuit diagrams) has no data.

## Usage

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute Analysis_iQFTvsQFT.ipynb   # figures from the stored data, ~1 min
```

`Experiments_iQFTvsQFT.ipynb` regenerates the data. Existing files are skipped unless `OVERWRITE = True`.
Figs. 4 and 5 take several hours for the largest $n$.

## Model and notation

Every gate $U_t$ is followed by the channel
$\Phi(\rho) = (1-\kappa)\, e^{-i\delta V}\rho\, e^{i\delta V} + \kappa \sum_\mu K_\mu \rho K_\mu^\dagger$,
with $V$ drawn from the GUE and $\{K_\mu\}$ cut from a Haar unitary. The final bit-reversal SWAPs are noiseless
(`NoiselessSwapNoiseModel`), except where stated below.

**In the code, `eps` is the coherent strength $\delta$ and `delta` is the dissipative weight $\kappa$ of the paper.**
File names follow the code convention (e.g. `fid_eps_006_n4.pkl` is $\delta = 0.06$; `new_delta_list*.txt` contains $\kappa_\star$).

The fidelity is $\mathcal F = \langle\psi|\rho|\psi\rangle$ (`echo_fidelity`), averaged over Haar-random input states.

## Data

| Fig. | files | content |
|---|---|---|
| 2(a) | `new_fidelity_unitary_noise_noswapnoise.data` ($n=3$–7), `..._toappend.data` ($n=8,9$) | static unitary noise, $\delta = 0.04$ |
| 2(b) | `new_fidelity_unitary_noise_uncorrelated_noswapnoise.data` | unitary noise redrawn at each gate, $\delta = 0.1$ |
|      | `new_fidelity_kraus_noise_{correlated,uncorrelated}_noswapnoise.data` | Kraus noise, $\kappa = 0.01$, fixed / redrawn at each gate |
| 3 | `fid_eps_{006,010,014}_n4.pkl` | $n=4$, $\delta \in \{0.06, 0.10, 0.14\}$, $\kappa \in [0, 0.02]$ |
| 4 | `new_delta_list{1..6}_noswapnoise.txt` | $\kappa_\star(\delta)$ for $n = 4..9$ (file index $= n-3$) |
| 5 | `n{5..8}_contour_{qft,iqft}_noswapnoise.pkl` | contours $\overline{\mathcal F} = 0.9$ (only $n = 5$–7 are plotted) |

Pickled `.data` files: `[F_QFT, std_QFT, F_iQFT, std_iQFT]` as functions of $n$.
`.pkl` files of Fig. 5: `[delta_list, fid_mean, fid_std, fid_std, kappa_list]`.

## Known issues (to be addressed before publication)

1. **iQFT gate order.** Within each block the code applies the gates in the mirror order of Eq. (iqft_block) of the paper;
   the simulated circuit is equivalent to applying the $R_{ij}$ *before* the $G_{ij}$. Both orders implement the QFT exactly,
   but the coherent exponent $\chi$ of the simulated circuit is about 5% smaller (e.g. $\chi = 21.00$ instead of $22.07$ at $n=4$).
   The standard QFT is the mirror image of Eq. (sched) and has exactly the same $\chi$.
   `IQFTPaper` (in `src/quantum_algorithms.py`) implements the order of the paper; `IQFT` is kept to reproduce the stored data.
2. **Fig. 3 uses noisy SWAPs.** Its data were produced before the SWAP fix (`FidelityRunner(noiseless_swaps=False)`),
   and the theory curve uses $T = 12$ and $18$ for $n=4$ (10 and 16 gates + 2 SWAPs).
3. **Kraus rank 1.** All simulations use `KrausMap(rank=1)`, i.e. a Haar-random unitary in the dissipative branch.
   The average fidelity does not depend on the rank, but the paper states $r = 2$.
4. **Static Kraus maps.** Except for Fig. 2(b) "time-uncorrelated", the Kraus map is drawn once per realisation and kept fixed
   during the circuit; Eq. (avg_fid_exact) is exact for maps redrawn at each gate.
5. **Fig. 4 statistics.** For $n = 8$ and $9$, each $\kappa_\star$ uses 10 and 2 input states per realisation (10 realisations);
   realisations without a bracketed crossing are discarded.

## History

This branch (`paper-dqft`) was cleaned from branch `Nadir` of
https://github.com/KristianWold/dissipative_qft (last commit before cleaning: `80b1863`),
which contains all exploratory notebooks, older data (including the local-noise studies) and their history.

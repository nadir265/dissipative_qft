"""Fig. 5 (check points): F_delta of QFT and iQFT under static GUE noise, kappa = 0, inside F >= 0.9.

The contours F = 0.9 of Fig. 5 are analytic: Eq. (avg_fid_exact) with F_delta = exp(-delta^2 chi).
These simulations check them: the contour point kappa_0.9(delta) also follows from the simulated F_delta
through Eq. (avg_fid_exact). The delta grid of Fig. 4 is too coarse here (F_QFT < 0.9 above delta ~ 0.03
for n = 7), so delta^2 = f ln(1/0.9) / chi_iQFT(n), with f = 0.1, 0.2, ..., 0.9.

Usage:
    python run_fig5_static.py            # n = 5..8
    python run_fig5_static.py 8          # only these n
Output: Data/data_Fig5/static_fidelity_n{n}.pkl (same format as Data/data_Fig4/static_fidelity_n{n}.pkl).
"""
import os, sys, time
import pickle as pkl
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from statevector import run_static
from quantum_algorithms import QFTPaper, IQFTPaper

THRESHOLD = 0.9
FRACTIONS = np.linspace(0.1, 0.9, 9)
REPS = 100
N_STATES = 10
DATA = os.path.join(ROOT, 'Data', 'data_Fig5')
CHI = pkl.load(open(os.path.join(ROOT, 'Data', 'data_Fig4', 'chi_exact_paper_circuits.pkl'), 'rb'))

if __name__ == '__main__':
    n_list = [int(a) for a in sys.argv[1:]] or [5, 6, 7, 8]
    os.makedirs(DATA, exist_ok=True)
    for n in n_list:
        path = os.path.join(DATA, f'static_fidelity_n{n}.pkl')
        if os.path.exists(path):
            print(f'{path} exists: skipped (delete it to regenerate)')
            continue
        t = time.time()
        seed = 2000 + n
        deltas = np.sqrt(FRACTIONS * np.log(1 / THRESHOLD) / CHI[n][1])
        fq, fi = run_static(n, deltas, REPS, N_STATES, seed, QFTPaper, IQFTPaper)
        out = dict(n=n, deltas=deltas, reps=REPS, n_states=N_STATES, seed=seed, fid_qft=fq, fid_iqft=fi,
                   model='static GUE, noise after gate, noiseless SWAPs, kappa = 0', circuits='QFTPaper/IQFTPaper')
        pkl.dump(out, open(path + '.tmp', 'wb'))
        os.replace(path + '.tmp', path)
        print(f'n = {n}: {time.time() - t:.0f} s', flush=True)

"""Fig. 4 (semi-analytic): F_delta of QFT and iQFT under static GUE noise, kappa = 0.

The crossover kappa_star(delta) then follows from Eq. (avg_fid_exact), without simulating the
dissipation (see src/statevector.py and the Fig. 4 section of Analysis_iQFTvsQFT.ipynb).
State-vector simulation, model of the paper (noise after each gate, QFTPaper/IQFTPaper, noiseless SWAPs).

Usage:
    python run_fig4_static.py             # n = 4..10, one after the other
    python run_fig4_static.py 9 10        # only these n (run several terminals in parallel)
Output: Data/data_Fig4/static_fidelity_n{n}.pkl, dict with
    fid_qft, fid_iqft: arrays (reps, len(deltas), n_states); deltas, n, reps, n_states, seed.
"""
import os, sys, time
import pickle as pkl
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from statevector import run_static
from quantum_algorithms import QFTPaper, IQFTPaper

DELTAS = np.linspace(0.01, 0.1, 10)
REPS = 100
N_STATES = 10
DATA = os.path.join(ROOT, 'Data', 'data_Fig4')

if __name__ == '__main__':
    n_list = [int(a) for a in sys.argv[1:]] or list(range(4, 11))
    os.makedirs(DATA, exist_ok=True)
    for n in n_list:
        path = os.path.join(DATA, f'static_fidelity_n{n}.pkl')
        if os.path.exists(path):
            print(f'{path} exists: skipped (delete it to regenerate)')
            continue
        t = time.time()
        seed = 1000 + n
        fq, fi = run_static(n, DELTAS, REPS, N_STATES, seed, QFTPaper, IQFTPaper)
        out = dict(n=n, deltas=DELTAS, reps=REPS, n_states=N_STATES, seed=seed, fid_qft=fq, fid_iqft=fi,
                   model='static GUE, noise after gate, noiseless SWAPs, kappa = 0', circuits='QFTPaper/IQFTPaper')
        pkl.dump(out, open(path + '.tmp', 'wb'))
        os.replace(path + '.tmp', path)
        print(f'n = {n}: {time.time() - t:.0f} s, F_QFT(delta=0.1) = {fq[:, -1].mean():.4f}, F_iQFT = {fi[:, -1].mean():.4f}',
              flush=True)

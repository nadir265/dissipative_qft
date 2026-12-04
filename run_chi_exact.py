"""Exact chi(n), Eq. (chi_exact), for QFTPaper and IQFTPaper, in parallel over t'.

chi = N/(N+1) sum_{t,t'} (|Tr U(t,t')|^2 - 1) / N^2, no sampling (see src/chi.py).
For each t' the propagator M = G_t ... G_{t'+1} is built gate by gate and its trace accumulated;
different t' are independent and run in separate processes.

Cost: about T^2/2 sparse-gate applications to a dense N x N matrix, T = n(n+1)/2 or n^2.
Memory: about 2 N^2 x 16 bytes per worker, plus ~0.2 GB (n=12: 0.8 GB, n=13: 2.4 GB, n=14: 9 GB).

Usage:
    python run_chi_exact.py 12 13            # these n, all cores
    python run_chi_exact.py 14 --workers 4   # limit the workers (memory)
    python run_chi_exact.py 3 4 5 6 7 8      # quick check against the known values
Output: Data/data_chi/chi_exact_n{n}.pkl = dict(n, chi_qft, chi_iqft, T_qft, T_iqft, seconds).
"""
import os, sys, time, argparse
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')   # one thread per process: parallelism comes from the workers
import pickle as pkl
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
DATA = os.path.join(ROOT, 'Data', 'data_chi')

_G = None


def _gates(n, which):
    from scipy import sparse
    from quantum_gates import Swap
    from quantum_algorithms import QFTPaper, IQFTPaper
    alg = (QFTPaper if which == 'qft' else IQFTPaper)(n)
    return [sparse.csr_matrix(g.get_unitary().astype(np.complex128)) for g in alg.gates if not isinstance(g, Swap)]


def _init(n, which):
    global _G
    _G = _gates(n, which)


def _row(tp):
    """sum_{t>tp} |Tr U(t,tp)|^2 / N^2."""
    N = _G[0].shape[0]
    M = None
    s = 0.0
    for t in range(tp + 1, len(_G)):
        M = _G[t].toarray() if M is None else _G[t] @ M
        s += abs(np.trace(M))**2
    return s / N**2


def chi(n, which, workers):
    from multiprocessing import Pool
    T = len(_gates(n, which))
    N = 2**n
    order = list(range(T - 1))   # longest rows first, for load balance
    if workers == 1:
        _init(n, which)
        rows = [_row(tp) for tp in order]
    else:
        with Pool(workers, initializer=_init, initargs=(n, which)) as pool:
            rows = list(pool.imap_unordered(_row, order, chunksize=1))
    total = T + 2 * sum(rows)    # diagonal terms give 1 each
    return N / (N + 1) * (total - T**2 / N**2), T


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('n', type=int, nargs='+')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    for n in a.n:
        path = os.path.join(DATA, f'chi_exact_n{n}.pkl')
        if os.path.exists(path):
            print(f'{path} exists: skipped')
            continue
        print(f'n = {n}: about {2 * 16 * 4**n / 1e9 + 0.2:.2f} GB per worker, {a.workers} workers', flush=True)
        t0 = time.time()
        cq, Tq = chi(n, 'qft', a.workers)
        print(f'   chi_QFT  = {cq:.6f}  (T = {Tq}, {time.time() - t0:.0f} s)', flush=True)
        ci, Ti = chi(n, 'iqft', a.workers)
        dt = time.time() - t0
        print(f'   chi_iQFT = {ci:.6f}  (T = {Ti}, {dt:.0f} s total)', flush=True)
        out = dict(n=n, chi_qft=cq, chi_iqft=ci, T_qft=Tq, T_iqft=Ti, seconds=dt,
                   model='static GUE, noise after gate, noiseless SWAPs, QFTPaper/IQFTPaper')
        pkl.dump(out, open(path + '.tmp', 'wb'))
        os.replace(path + '.tmp', path)

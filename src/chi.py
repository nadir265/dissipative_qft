"""Exact second-order coherent exponent chi(n) (Eq. chi_exact of the paper).

For a static GUE perturbation V (N^{-1} <Tr V^2> = 1), averaged over V and over
Haar-random inputs,

    F_delta = 1 - delta^2 chi + O(delta^4),
    chi = N/(N+1) sum_{t,t'} ( |Tr U(t,t')|^2 - 1 ) / N^2 ,

where U(t,t') is the ideal propagator between the noise insertions t' and t.
No sampling is involved.
"""
import numpy as np
from quantum_gates import Swap


def chi_exact(algorithm, noise_after_gate=True):
    """chi of a QFT/IQFT object; the final SWAPs are taken as noiseless.

    noise_after_gate=True: noise inserted after each gate (frames U_1, U_2 U_1, ...);
    False: before each gate (frames 1, U_1, ...), as in the default NoiseModel.
    """
    mats = [g.get_unitary().astype(complex) for g in algorithm.gates if not isinstance(g, Swap)]
    N = mats[0].shape[0]
    frames = [np.eye(N, dtype=complex)]
    for M in mats:
        frames.append(M @ frames[-1])
    frames = frames[1:] if noise_after_gate else frames[:-1]
    T = len(frames)

    # Tr(P_t^dag P_t') for all pairs, via one matrix product of the flattened frames
    flat = np.array([P.ravel() for P in frames])
    overlaps = flat.conj() @ flat.T
    return N / (N + 1) * (np.sum(np.abs(overlaps) ** 2) - T**2) / N**2


def chi_exact_lowmem(algorithm):
    """Same as chi_exact(noise_after_gate=True), without storing all the frames.

    Tr U(t,t') is accumulated by propagating M = G_t ... G_{t'+1} from each t'. Memory O(N^2),
    time O(T^2 N^2) with sparse gates; usable up to n ~ 12.
    """
    from scipy import sparse
    gates = [sparse.csr_matrix(g.get_unitary().astype(complex)) for g in algorithm.gates if not isinstance(g, Swap)]
    N = gates[0].shape[0]
    T = len(gates)
    total = float(T)                       # t = t' terms, |Tr 1|^2 / N^2 = 1 each
    for tp in range(T):
        M = np.eye(N, dtype=complex)
        for t in range(tp + 1, T):
            M = gates[t] @ M               # U(t, t') in the frame numbering of chi_exact
            total += 2 * abs(np.trace(M))**2 / N**2
    return N / (N + 1) * (total - T**2 / N**2)


# --- parallel version (Table 1 and the exact chi of Figs. 4 and 5) ----------------------------------
# The worker functions live in this module (not in a notebook), so that multiprocessing can start them
# in separate processes on every platform (macOS and Windows use the 'spawn' start method).
_GATES = None


def _sparse_gates(n, which):
    from scipy import sparse
    from quantum_algorithms import QFTPaper, IQFTPaper
    alg = (QFTPaper if which == 'qft' else IQFTPaper)(n)
    return [sparse.csr_matrix(g.get_unitary().astype(np.complex128)) for g in alg.gates if not isinstance(g, Swap)]


def _init_worker(n, which):
    global _GATES
    _GATES = _sparse_gates(n, which)


def _row(tp):
    """sum_{t > tp} |Tr U(t, tp)|^2 / N^2, propagating M = G_t ... G_{tp+1} gate by gate."""
    N = _GATES[0].shape[0]
    M = None
    s = 0.0
    for t in range(tp + 1, len(_GATES)):
        M = _GATES[t].toarray() if M is None else _GATES[t] @ M
        s += abs(np.trace(M))**2
    return s / N**2


def chi_exact_parallel(n, which, workers=None):
    """Exact chi(n) of QFTPaper ('qft') or IQFTPaper ('iqft'), in parallel over t'.

    Same result as chi_exact_lowmem. Cost about T^2/2 sparse-gate products with a dense N x N matrix;
    memory about 2 x 16 x 4^n bytes per worker (n = 12: 0.8 GB, n = 13: 2.4 GB, n = 14: 9 GB).
    workers=1 runs in the current process. Returns (chi, T).
    """
    import os
    import multiprocessing as mp
    gates = _sparse_gates(n, which)
    T, N = len(gates), gates[0].shape[0]
    order = list(range(T - 1))
    workers = workers or os.cpu_count()
    if workers == 1:
        _init_worker(n, which)
        rows = [_row(tp) for tp in order]
    else:
        # one BLAS thread per worker: the parallelism comes from the processes (otherwise they compete for the cores)
        keys = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
        old = {k: os.environ.get(k) for k in keys}
        os.environ.update({k: '1' for k in keys})
        try:
            with mp.get_context('spawn').Pool(workers, initializer=_init_worker, initargs=(n, which)) as pool:
                rows = list(pool.imap_unordered(_row, order, chunksize=1))
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    total = T + 2 * sum(rows)          # the T diagonal terms give 1 each
    return N / (N + 1) * (total - T**2 / N**2), T

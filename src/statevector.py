"""State-vector simulation of the QFT/iQFT under static unitary (GUE) noise.

For kappa = 0 the noisy circuit maps pure states to pure states, so the fidelity
F_delta = |<psi| U^dag(T,1) U_delta(T,1) |psi>|^2 can be computed with state vectors instead of
density matrices (cost O(N^2) instead of O(N^3) per gate). This is all that Figs. 4 and 5 need:
the dissipative part enters through Eq. (avg_fid_exact), validated numerically in Fig. 3.

Convention of the paper: U_t -> e^{-i delta V} U_t (noise after each gate). The final bit-reversal
SWAPs are noiseless and act equally on the ideal and noisy states, so they are omitted.
V is drawn as in noise_models.HermitianNoise (N^{-1} <Tr V^2> = 1).
"""
import numpy as np
from scipy import sparse
from quantum_gates import Swap


def circuit_gates(algorithm):
    """Sparse matrices of the (non-SWAP) gates of a QFT/IQFT object, in order of application."""
    return [sparse.csr_matrix(g.get_unitary().astype(np.complex128))
            for g in algorithm.gates if not isinstance(g, Swap)]


def gue(d, rng):
    A = rng.normal(0, 1, (d, d)) / np.sqrt(d)
    B = rng.normal(0, 1, (d, d)) / np.sqrt(d)
    H = A + 1j * B
    return (H + H.conj().T) / 2


def haar_states(n_states, d, rng):
    X = rng.normal(0, 1, (d, n_states)) + 1j * rng.normal(0, 1, (d, n_states))
    return X / np.linalg.norm(X, axis=0)


def static_fidelity(gates, V, deltas, psi0, noise_after_gate=True):
    """Fidelities, shape (len(deltas), n_states), for one realisation V of the static noise."""
    lam, Q = np.linalg.eigh(V)
    ideal = psi0
    for G in gates:
        ideal = G @ ideal
    out = np.empty((len(deltas), psi0.shape[1]))
    for k, delta in enumerate(deltas):
        phase = np.exp(-1j * delta * lam)[:, None]
        psi = psi0
        for G in gates:
            if not noise_after_gate:
                psi = Q @ (phase * (Q.conj().T @ psi))
            psi = G @ psi
            if noise_after_gate:
                psi = Q @ (phase * (Q.conj().T @ psi))
        out[k] = np.abs(np.sum(ideal.conj() * psi, axis=0))**2
    return out


def run_static(n, deltas, reps, n_states, seed, qft_class, iqft_class):
    """F_delta of QFT and iQFT for `reps` realisations of V, the same V and inputs for both circuits.

    Returns fid_qft, fid_iqft with shape (reps, len(deltas), n_states).
    """
    rng = np.random.default_rng(seed)
    d = 2**n
    g_q = circuit_gates(qft_class(n))
    g_i = circuit_gates(iqft_class(n))
    fq = np.empty((reps, len(deltas), n_states))
    fi = np.empty_like(fq)
    for r in range(reps):
        V = gue(d, rng)
        psi0 = haar_states(n_states, d, rng)
        fq[r] = static_fidelity(g_q, V, deltas, psi0)
        fi[r] = static_fidelity(g_i, V, deltas, psi0)
    return fq, fi


def kappa_star(F_qft, F_iqft, T_qft, T_iqft, N):
    """Crossover of Eq. (avg_fid_exact): (1-k)^(T_iqft-T_qft) = (F_qft - 1/N) / (F_iqft - 1/N).

    NaN where there is no crossover (F_iqft <= F_qft).
    """
    ratio = (np.asarray(F_qft) - 1 / N) / (np.asarray(F_iqft) - 1 / N)
    with np.errstate(invalid='ignore', divide='ignore'):
        k = 1 - ratio**(1 / (T_iqft - T_qft))
    return np.where((ratio > 0) & (ratio < 1), k, np.nan)

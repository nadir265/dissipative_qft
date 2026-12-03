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

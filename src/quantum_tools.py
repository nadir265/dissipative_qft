"""State sampling, fidelity and channel-composition utilities.

States are stored as batches of density matrices with shape (N, d, d).
"""
import numpy as np


def echo_fidelity(state1, state2):
    """Tr(rho1 rho2 rho1).

    For a pure reference state rho1 = |psi><psi| this equals <psi|rho2|psi>,
    i.e. the state fidelity used in the paper (not its square root).
    """
    if len(state1.shape) == 2:
        axis1 = 0
        axis2 = 1
    else:
        axis1 = 1
        axis2 = 2

    A = state1 @ state2 @ state1
    fidelity = np.trace(A, axis1=axis1, axis2=axis2)
    return np.real(fidelity)


def generate_state(N, d):
    """N Haar-random pure states of dimension d (normalised complex Gaussian vectors)."""
    X = np.random.normal(0, 1, (N, d, 1)) + 1j * np.random.normal(0, 1, (N, d, 1))
    XX = np.matmul(X, np.transpose(X.conj(), (0, 2, 1)))
    state = XX / np.trace(XX, axis1=1, axis2=2).reshape(-1, 1, 1)

    return state


def generate_haar(N, d):
    """N Haar-random pure states of dimension d (via QR of a Gaussian vector)."""
    X = np.random.normal(0, 1, (N, d, 1)) + 1j * np.random.normal(0, 1, (N, d, 1))
    Q, _ = np.linalg.qr(X)
    state = np.matmul(Q, np.transpose(Q.conj(), (0, 2, 1)))
    return state


def generate_unitary(d1=None, d2=None):
    """First d2 columns of a d1 x d1 Haar (CUE) unitary (QR with phase fix, Mezzadri 2007)."""
    G = np.random.normal(0, 1, (d1, d2)) + 1j * np.random.normal(0, 1, (d1, d2))
    Q, R = np.linalg.qr(G)
    D = np.diag(np.sign(np.diag(R)))
    U = Q @ D

    return U


class IdentityChannel:
    def __call__(self, state):
        return state


class DilutedChannel:
    """rho -> (1 - p) channel_a(rho) + p channel_b(rho)."""

    def __init__(self, channel_a, channel_b, p=0.5):
        self.channel_a = channel_a
        self.channel_b = channel_b

        self.p = np.array(p).reshape(1, 1, 1)

    def __call__(self, state):
        N = state.shape[0]

        state_a = self.channel_a(state)
        state_b = self.channel_b(state)

        p = np.repeat(self.p, N, axis=0)

        state = (1 - p) * state_a + p * state_b

        return state


class ConcatChannel:
    """rho -> channel_b(channel_a(rho))."""

    def __init__(self, channel_a, channel_b):
        self.channel_a = channel_a
        self.channel_b = channel_b

    def __call__(self, state):
        state = self.channel_a(state)
        state = self.channel_b(state)

        return state

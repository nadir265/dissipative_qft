import numpy as np
import tensorflow as tf


def quantum_state_fidelity(state1, state2):
    if len(state1.shape) == 2:
        axis1 = 0
        axis2 = 1
    else:
        axis1 = 1
        axis2 = 2

    A = tf.linalg.sqrtm(state1)
    A = A @ state2 @ A
    A = tf.linalg.sqrtm(A)
    fidelity = np.abs(np.trace(A, axis1=axis1, axis2=axis2)) ** 2
    return fidelity


def echo_fidelity(state1, state2):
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
    X = np.random.normal(0, 1, (N, d, 1)) + 1j * np.random.normal(0, 1, (N, d, 1))
    XX = np.matmul(X, np.transpose(X.conj(), (0, 2, 1)))
    state = XX / np.trace(XX, axis1=1, axis2=2)[:, np.newaxis, np.newaxis]

    return state


def generate_haar(N, d):
    X = np.random.normal(0, 1, (N, d, 1)) + 1j * np.random.normal(0, 1, (N, d, 1))
    Q, _ = np.linalg.qr(X)
    state = np.matmul(Q, np.transpose(Q.conj(), (0, 2, 1)))
    return state


def generate_unitary(d1=None, d2=None):
    G = np.random.normal(0, 1, (d1, d2)) + 1j * np.random.normal(0, 1, (d1, d2))
    Q, R = np.linalg.qr(G)
    D = np.diag(np.sign(np.diag(R)))
    U = Q @ D

    return U


class IdentityChannel:
    def __call__(self, state):
        return state


class DilutedChannel:
    def __init__(self, channel_a, channel_b, p=0.5):
        self.channel_a = channel_a
        self.channel_b = channel_b
        if isinstance(p, float):
            p = np.array([p])

        self.p = np.array(p).reshape(-1, 1, 1)

    def __call__(self, state):
        Nb = state.shape[0]
        b = self.p.shape[0]
        N = Nb // b

        state_a = self.channel_a(state)
        state_b = self.channel_b(state)

        p = np.repeat(self.p, N, axis=0)

        state = (1 - p) * state_a + p * state_b

        return state


class ConcatChannel:
    def __init__(self, channel_a, channel_b):
        self.channel_a = channel_a
        self.channel_b = channel_b

    def __call__(self, state):
        state = self.channel_a(state)
        state = self.channel_b(state)

        return state

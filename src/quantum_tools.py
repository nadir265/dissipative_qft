import numpy as np
import tensorflow as tf
from scipy.linalg import sqrtm

"""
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
"""

def echo_fidelity(state1, state2):
    """Consistent with |<psi|phi>|^2 when state1 = |psi><psi| and state2 = |phi><phi|"""
    if len(state1.shape) == 2:
        axis1 = 0
        axis2 = 1
    else:
        axis1 = 1
        axis2 = 2

    A = state1 @ state2 @ state1
    fidelity = np.trace(A, axis1=axis1, axis2=axis2)
    return np.real(fidelity)

def kron(*args):
    length = len(args)
    A = args[0]
    for i in range(1, length):
        A = np.kron(A, args[i])

    return A


def generate_state(N, d):
    X = np.random.normal(0, 1, (N, d, 1)) + 1j * np.random.normal(0, 1, (N, d, 1))
    XX = np.matmul(X, np.transpose(X.conj(), (0, 2, 1)))
    state = XX / np.trace(XX, axis1=1, axis2=2).reshape(-1, 1, 1)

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

def reshuffle(A):
    d = int(np.sqrt(A.shape[0]))
    A = np.reshape(A, (d, d, d, d))
    A = np.einsum("jklm -> jlkm", A)
    A = np.reshape(A, (d**2, d**2))

    return A

def algorithm_to_superoperator(algorithm):
    n = algorithm.n
    d = 2**n
    choi = np.zeros((d**2, d**2), dtype = "complex128")
    for i in range(d):
        for j in range(d):
            basis = np.zeros((1, d, d), dtype = "complex128")
            basis[0, i, j] = 1
            state = algorithm(basis)
            choi += np.kron(state[0], basis[0])
    
    superoperator = reshuffle(choi)

    return superoperator

def state_fidelity(A, B):
    sqrtB = sqrtm(B)
    C = sqrtB @ A @ sqrtB

    sqrtC = sqrtm(C)
    fidelity = np.trace(sqrtC)
    return np.abs(fidelity) ** 2


def channel_spectrum(super_operator, use_coords=True, keep_unity=True, tol=1e-4):
    eig, _ = np.linalg.eig(super_operator)

    if not keep_unity:
        mask = np.abs(tf.math.real(eig) - 1) > tol
        eig = eig[mask]

    if use_coords:
        x = np.real(eig)
        y = np.imag(eig)
        eig = np.concatenate((x.reshape(-1, 1), y.reshape(-1, 1)), axis=1)

    return eig



class IdentityChannel:
    def __call__(self, state):
        return state


class DilutedChannel:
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
    def __init__(self, channel_a, channel_b):
        self.channel_a = channel_a
        self.channel_b = channel_b

    def __call__(self, state):
        state = self.channel_a(state)
        state = self.channel_b(state)

        return state



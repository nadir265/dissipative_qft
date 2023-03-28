import numpy as np
from scipy.linalg import expm, sqrtm


def quantum_state_fidelity(state1, state2):
    A = sqrtm(state1)
    A = A @ state2 @ A
    A = sqrtm(A)
    fidelity = np.abs(np.trace(A)) ** 2
    return fidelity


def generate_state(N, d):
    X = np.random.normal(0, 1, (N, d, 1)) + 1j * np.random.normal(0, 1, (N, d, 1))
    XX = np.matmul(X, np.transpose(X.conj(), (0, 2, 1)))
    state = XX / np.trace(XX, axis1=1, axis2=2)[:, np.newaxis, np.newaxis]

    return state


def generate_unitary(d1=None, d2=None):
    G = np.random.normal(0, 1, (d1, d2)) + 1j * np.random.normal(0, 1, (d1, d2))
    Q, R = np.linalg.qr(G)
    D = np.diag(np.sign(np.diag(R)))
    U = Q @ D

    return U


class KrausMap:
    def __init__(self, d, rank):
        self.d = d
        self.rank = rank
        self.initialize()

    def __call__(self, state):
        state = np.expand_dims(state, axis=1)
        Kstate = np.matmul(self.kraus, state)
        KstateK = np.matmul(Kstate, np.transpose(self.kraus.conj(), axes=(0, 1, 3, 2)))
        state = np.sum(KstateK, axis=1)

        return state

    def initialize(self):
        U = generate_unitary(self.rank * self.d, self.d)
        self.kraus = U[:, : self.d].reshape(1, self.rank, self.d, self.d)


class DilutedUnitary:
    def __init__(self, U=None, p=0.5, kraus_map=None):
        self.U = U.reshape(1, 1, U.shape[0], U.shape[1])
        self.p = p
        if kraus_map is not None:
            self.kraus = np.concatenate(
                [np.sqrt(1 - p) * self.U, np.sqrt(p) * kraus_map.kraus], axis=1
            )
        else:
            self.kraus = self.U

    def __call__(self, state):
        state = np.expand_dims(state, axis=1)
        Kstate = np.matmul(self.kraus, state)
        KstateK = np.matmul(Kstate, np.transpose(self.kraus.conj(), axes=(0, 1, 3, 2)))
        state = np.sum(KstateK, axis=1)

        return state


class HermitianNoise:
    def __init__(self, d=None, delta=0.01):
        self.d = d
        self.delta = delta
        self.initialize()

    def __call__(self, rho):
        rho = self.U @ rho @ self.U.conj().T
        return rho

    def initialize(self):
        A = np.random.normal(0, 1 / np.sqrt(self.d), (self.d, self.d))
        B = np.random.normal(0, 1 / np.sqrt(self.d), (self.d, self.d))
        H = A + 1j * B
        H = (H + H.conj().T) / 2
        self.U = expm(-1j * self.delta * H)


class NoiseModel:
    def __init__(self, hermitian_noise=None, kraus_map=None, p=0.5):
        self.hermitian_noise = hermitian_noise
        self.kraus_map = kraus_map
        self.p = p

    def __call__(self, gate):
        self.U = gate.U

        if self.hermitian_noise is not None:
            self.U = self.U @ self.hermitian_noise.U

        quantum_channel = DilutedUnitary(U=self.U, p=self.p, kraus_map=self.kraus_map)

        return quantum_channel

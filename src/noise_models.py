import numpy as np
from scipy.linalg import expm
from quantum_tools import *


class HermitianNoise:
    def __init__(self, d=2, delta=0.01):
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


class KrausMap:
    def __init__(self, d=2, rank=1):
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


class NoiseModel:
    def __init__(
        self,
        hermitian_noise=None,
        kraus_map=None,
        p=0.5,
        concat_kraus=False,
        regenerate=False,
    ):
        self.hermitian_noise = hermitian_noise
        self.kraus_map = kraus_map
        self.p = p
        self.concat_kraus = concat_kraus
        self.regenerate = regenerate

    def __call__(self, gate):
        quantum_channel = gate

        if self.hermitian_noise is not None:
            quantum_channel = ConcatChannel(self.hermitian_noise, quantum_channel)
            if self.regenerate:
                self.hermitian_noise.initialize()

        if self.kraus_map is not None:
            if self.concat_kraus:
                noise_channel = DilutedChannel(
                    IdentityChannel(), self.kraus_map, p=self.p
                )
                quantum_channel = ConcatChannel(noise_channel, quantum_channel)
            else:
                quantum_channel = DilutedChannel(
                    quantum_channel, self.kraus_map, p=self.p
                )
            if self.regenerate:
                self.kraus_map.initialize()

        return quantum_channel

    def initialize(self, d):
        if self.hermitian_noise is not None:
            self.hermitian_noise.initialize(d=d)
        if self.kraus_map is not None:
            self.kraus_map.initialize(d=d)

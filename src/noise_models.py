"""Noise models.

Notation: in the code `eps` is the coherent strength delta of the paper and
`delta` (NoiseModel.delta) is the dissipative weight kappa of the paper.
Each gate U is replaced by U o Phi (noise before the gate, default) or by Phi o U
(noise_after_gate=True, the convention of the paper, U_t -> e^{-i delta V} U_t), with
    Phi(rho) = (1 - kappa) e^{-i delta V} rho e^{i delta V} + kappa sum_mu K_mu rho K_mu^dag .
The two conventions differ only by a shift of one gate step (a boundary effect in chi).

With gate_in_kraus_branch=False the gate is applied only in the coherent branch, as in the
model of the paper (Kraus operators sqrt(1-kappa) e^{-i delta V} U and sqrt(kappa) K_mu):
    rho -> (1 - kappa) e^{-i delta V} U rho U^dag e^{i delta V} + kappa sum_mu K_mu rho K_mu^dag
(with U e^{-i delta V} if noise_after_gate=False). For Haar-random Kraus maps both choices give
the same average fidelity, since the ensemble is invariant under K_mu -> K_mu U.
"""
import numpy as np
from scipy.linalg import expm
from quantum_tools import generate_unitary, IdentityChannel, DilutedChannel, ConcatChannel
from quantum_gates import Swap


class NoiseModel:
    def __init__(
        self,
        hermitian_noise=None,
        kraus_map=None,
        delta=0.5,
        concat_kraus=False,
        regenerate=False,
        noise_after_gate=False,
        gate_in_kraus_branch=True,
    ):
        self.hermitian_noise = hermitian_noise
        self.kraus_map = kraus_map
        self.delta = delta
        self.concat_kraus = concat_kraus
        self.regenerate = regenerate
        self.noise_after_gate = noise_after_gate
        self.gate_in_kraus_branch = gate_in_kraus_branch

    def __call__(self, gate):
        quantum_channel = gate

        if self.hermitian_noise is not None:
            self.hermitian_noise.set_gate(gate)
            noise_channel = self.hermitian_noise
        else:
            noise_channel = IdentityChannel()

        if self.kraus_map is not None and not self.gate_in_kraus_branch:
            # model of the paper: the gate acts only in the coherent branch
            self.kraus_map.set_gate(gate)
            if self.noise_after_gate:
                coherent_branch = ConcatChannel(quantum_channel, noise_channel)
            else:
                coherent_branch = ConcatChannel(noise_channel, quantum_channel)
            return DilutedChannel(coherent_branch, self.kraus_map, self.delta)

        if self.kraus_map is not None:
            self.kraus_map.set_gate(gate)
            noise_channel = DilutedChannel(noise_channel, self.kraus_map, self.delta)

        if self.noise_after_gate:
            quantum_channel = ConcatChannel(quantum_channel, noise_channel)
        else:
            quantum_channel = ConcatChannel(noise_channel, quantum_channel)

        return quantum_channel

    def initialize(self):
        if self.hermitian_noise is not None:
            self.hermitian_noise.initialize()
        if self.kraus_map is not None:
            self.kraus_map.initialize()


class NoiselessSwapNoiseModel(NoiseModel):
    def __call__(self, gate):
        if isinstance(gate, Swap):
            return gate
        return super().__call__(gate)


class HermitianNoise:
    def __init__(self, d=2, eps=0.01, resample=False):
        self.d = d
        self.eps = eps
        self.resample = resample
        self.initialize()

    def __call__(self, rho):
        if self.resample:
            self.initialize()
        rho = self.U @ rho @ self.U.conj().T
        return rho

    def initialize(self):
        A = np.random.normal(0, 1, (self.d, self.d)).astype(np.complex64)/np.sqrt(self.d)
        
        B = np.random.normal(0, 1, (self.d, self.d)).astype(np.complex64)/np.sqrt(self.d)

        H = A + 1j * B
        self.H = (H + H.conj().T) / 2

        self.U = expm(-1j * self.eps * self.H)

    def set_eps(self, eps):
        self.eps = eps
        self.U = expm(-1j * self.eps * self.H)

    def set_gate(self, gate):
        pass


class KrausMap:
    def __init__(self, d=2, rank=1, resample=False):
        self.d = d
        self.rank = rank
        self.initialize()
        self.resample = resample

    def __call__(self, state):
        if self.resample:
            self.initialize()
        state = np.expand_dims(state, axis=1)
        Kstate = np.matmul(self.kraus, state)
        KstateK = np.matmul(Kstate, np.transpose(self.kraus.conj(), axes=(0, 1, 3, 2)))
        state = np.sum(KstateK, axis=1)

        return state

    def initialize(self):
        U = generate_unitary(self.rank * self.d, self.d).astype(np.complex64)
        self.kraus = U[:, : self.d].reshape(1, self.rank, self.d, self.d)

    def set_gate(self, gate):
        pass

import numpy as np
from copy import copy, deepcopy
from quantum_gates import *


class QFT:
    def __init__(self, n, noise_model=None):
        self.n = n
        self.gates = []
        for q in range(n - 1):
            self.gates.append(Hadamard(n, q))
            for p in range(q + 1):
                self.gates.append(CRp(n, p, q + 1, np.pi / 2 ** (q - p + 1)))

        self.gates.append(Hadamard(n, n - 1))

        for q in range(n // 2):
            self.gates.append(Swap(n, q, n - q - 1))

        if noise_model is not None:
            self.gates = [noise_model(gate) for gate in self.gates]

    def __call__(self, state, inverse=False):
        if not inverse:
            for gate in self.gates:
                state = gate(state)
        else:
            for gate in reversed(self.gates):
                state = gate(state, inverse=True)
        return state

    def get_U(self):
        U = np.eye(2**self.n)
        for gate in self.gates:
            U = gate.U @ U
        return U


class IQFT:
    def __init__(self, n, noise_model=None):
        self.n = n
        self.gates = []
        for q in range(n - 1):
            self.gates.append(Hadamard(n, q))
            for p in range(q + 1):
                self.gates.append(GGate(n, p, q + 1, np.pi / 2 ** (q - p + 1)))
            for p in range(q + 1):
                self.gates.append(RGate(n, p, q + 1))

        self.gates.append(Hadamard(n, n - 1))

        for q in range(n // 2):
            self.gates.append(Swap(n, q, n - q - 1))

        if noise_model is not None:
            self.gates = [noise_model(gate) for gate in self.gates]

    def __call__(self, rho):
        for gate in self.gates:
            rho = gate(rho)
        return rho

    def get_U(self):
        U = np.eye(2**self.n)
        for gate in self.gates:
            U = gate.U @ U
        return U

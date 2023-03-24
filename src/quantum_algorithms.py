import numpy as np
from copy import copy, deepcopy
from quantum_gates import *


class QFT:
    def __init__(self, n):
        self.n = n
        self.gates = []
        for q in range(n):
            self.gates.append(Hadamard(n, q))
            for p in range(q + 1, n):
                self.gates.append(CRp(n, q, p, np.pi / 2 ** (p - q)))

        for q in range(n // 2):
            self.gates.append(Swap(n, q, n - q - 1))

    def __call__(self, rho):
        for gate in self.gates:
            rho = gate(rho)
        return rho

    def get_U(self):
        U = np.eye(2**self.n)
        for gate in self.gates:
            U = gate.U @ U
        return U


class IQFT:
    def __init__(self, n):
        self.n = n
        self.gates = []
        for q in range(n):
            self.gates.append(Hadamard(n, q))
            for p in range(q + 1, n):
                self.gates.append(CRp(n, q, p, np.pi / 2 ** (p - q)))

        for q in range(n // 2):
            self.gates.append(Swap(n, q, n - q - 1))

    def __call__(self, rho):
        for gate in self.gates:
            rho = gate(rho)
        return rho

    def get_U(self):
        U = np.eye(2**self.n)
        for gate in self.gates:
            U = gate.U @ U
        return U

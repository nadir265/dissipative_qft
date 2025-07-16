import numpy as np
from copy import copy, deepcopy
from quantum_gates import *
from quantum_tools import echo_fidelity, generate_state
from tqdm.notebook import tqdm


class QFT:
    def __init__(self, n, noise_model=None, verbose=False):
        self.n = n
        self.noise_model = noise_model
        self.verbose = verbose

        self.gates = []
        for q in range(n - 1):
            self.gates.append(Hadamard(n, q))
            for p in range(q + 1):
                self.gates.append(CRp(n, p, q + 1, np.pi / 2 ** (q - p + 1)))

        self.gates.append(Hadamard(n, n - 1))

        for q in range(n // 2):
            self.gates.append(Swap(n, q, n - q - 1))

    def __call__(self, state):
        if self.verbose:
            decorator = tqdm
        else:
            decorator = lambda x: x
        for gate in decorator(self.gates):
            if self.noise_model is not None:
                gate = self.noise_model(gate)
            state = gate(state)
        return state

    def get_unitary(self):
        U = np.eye(2**self.n)
        for gate in self.gates:
            U = gate.get_unitary() @ U
        return U


class IQFT:
    def __init__(self, n, noise_model=None, verbose=False):
        self.n = n
        self.noise_model = noise_model
        self.verbose = verbose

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

    def __call__(self, state):
        if self.verbose:
            decorator = tqdm
        else:
            decorator = lambda x: x
        for gate in decorator(self.gates):
            if self.noise_model is not None:
                gate = self.noise_model(gate)
            state = gate(state)
        return state

    def get_unitary(self):
        U = np.eye(2**self.n)
        for gate in self.gates:
            U = gate.get_unitary() @ U
        return U


class Identity:
    def __init__(self, n, L, noise_model=None, verbose=False):
        self.n = n
        self.noise_model = noise_model
        self.verbose = verbose

        self.gates = []
        for _ in range(L):
            self.gates.append(Identity(n, 0))

    def __call__(self, state):
        if self.verbose:
            decorator = tqdm
        else:
            decorator = lambda x: x
        for gate in decorator(self.gates):
            if self.noise_model is not None:
                gate = self.noise_model(gate)
            state = gate(state)
        return state

    def get_unitary(self):
        U = np.eye(2**self.n)
        for gate in self.gates:
            U = gate.get_unitary() @ U
        return U

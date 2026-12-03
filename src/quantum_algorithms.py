"""Standard QFT and improved QFT (iQFT) circuits as ordered gate lists.

The noise model, if given, wraps every gate in self.gates (including the final
SWAPs unless NoiselessSwapNoiseModel is used).
"""
import numpy as np
from quantum_gates import Hadamard, CRp, GGate, RGate, GGatePaper, RGatePaper, Swap
from tqdm.auto import tqdm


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


class IQFTPaper(IQFT):
    """iQFT with the gate order of the paper, Eqs. (sched)-(iqft_block):

        block i = H_i, G_{i,i+1} ... G_{i,n-1}, R_{i,i+1} ... R_{i,n-1}

    followed by the bit-reversal SWAPs. It implements the same unitary as QFT and IQFT.

    IQFT (above) builds the blocks around the higher-index qubit k (gates on (p, k), p < k,
    followed by H_k): this is the time-reversed QFT. For the QFT this does not change chi
    (H and the controlled phases are symmetric matrices), but R is not symmetric, so IQFT is a
    different circuit, equivalent to the paper's with the R before the G, and its chi is ~5% smaller.
    """

    def __init__(self, n, noise_model=None, verbose=False):
        self.n = n
        self.noise_model = noise_model
        self.verbose = verbose

        self.gates = []
        for i in range(n):
            self.gates.append(Hadamard(n, i))
            for j in range(i + 1, n):
                self.gates.append(GGatePaper(n, i, j, np.pi / 2 ** (j - i)))
            for j in range(i + 1, n):
                self.gates.append(RGatePaper(n, i, j))

        for q in range(n // 2):
            self.gates.append(Swap(n, q, n - q - 1))


class QFTPaper(QFT):
    """Standard QFT with the gate order of the paper, Eq. (sched):

        block i = H_i, C_rot(i, i+1) ... C_rot(i, n-1)

    followed by the bit-reversal SWAPs. Same unitary as QFT, which is its time-reversed,
    relabelled version. With noise before each gate, QFT has the chi of the paper; with noise
    after each gate (the convention of the paper), QFTPaper has it.
    """

    def __init__(self, n, noise_model=None, verbose=False):
        self.n = n
        self.noise_model = noise_model
        self.verbose = verbose

        self.gates = []
        for i in range(n):
            self.gates.append(Hadamard(n, i))
            for j in range(i + 1, n):
                self.gates.append(CRp(n, i, j, np.pi / 2 ** (j - i)))

        for q in range(n // 2):
            self.gates.append(Swap(n, q, n - q - 1))

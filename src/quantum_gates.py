import numpy as np
from copy import copy, deepcopy
from scipy.linalg import expm


def swap_unitary(n, q1, q2):
    zero_zero = np.zeros((2, 2))
    zero_zero[0, 0] = 1

    zero_one = np.zeros((2, 2))
    zero_one[0, 1] = 1

    one_zero = np.zeros((2, 2))
    one_zero[1, 0] = 1

    one_one = np.zeros((2, 2))
    one_one[1, 1] = 1

    d1 = 2**q1
    d2 = 2 ** (q2 - q1 - 1)
    d3 = 2 ** (n - q2 - 1)

    zero_zero_full = np.kron(np.eye(d1), zero_zero)
    zero_zero_full = np.kron(zero_zero_full, np.eye(d2))
    zero_zero_full = np.kron(zero_zero_full, zero_zero)
    zero_zero_full = np.kron(zero_zero_full, np.eye(d3))

    zero_one_full = np.kron(np.eye(d1), zero_one)
    zero_one_full = np.kron(zero_one_full, np.eye(d2))
    zero_one_full = np.kron(zero_one_full, one_zero)
    zero_one_full = np.kron(zero_one_full, np.eye(d3))

    one_zero_full = np.kron(np.eye(d1), one_zero)
    one_zero_full = np.kron(one_zero_full, np.eye(d2))
    one_zero_full = np.kron(one_zero_full, zero_one)
    one_zero_full = np.kron(one_zero_full, np.eye(d3))

    one_one_full = np.kron(np.eye(d1), one_one)
    one_one_full = np.kron(one_one_full, np.eye(d2))
    one_one_full = np.kron(one_one_full, one_one)
    one_one_full = np.kron(one_one_full, np.eye(d3))

    U = zero_zero_full + zero_one_full + one_zero_full + one_one_full
    U = U.astype(np.complex128)

    return U


def pad_unitary(U, n, target_qubits):
    if not isinstance(target_qubits, list):
        target_qubits = [target_qubits]
    d = U.shape[0]
    num_qubits = int(np.log2(d))

    if num_qubits != len(target_qubits):
        raise ValueError("Gate and target qubits are incompatible")

    q1 = target_qubits[0]
    d1 = 2**q1
    d2 = 2 ** (n - q1 - len(target_qubits))

    U = np.kron(np.eye(d1), U)
    U = np.kron(U, np.eye(d2))

    if num_qubits > 1:
        q2 = target_qubits[1]
        if q2 != q1 + 1:
            U_swap = swap_unitary(n, q1 + 1, q2)
            U = U_swap @ U @ U_swap

    return U


class Swap:
    def __init__(self, n, q1, q2):
        self.U = swap_unitary(n, q1, q2)

    def __call__(self, rho, inverse=False):
        if not inverse:
            rho = self.U @ rho @ self.U.conj().T
        else:
            rho = self.U.conj().T @ rho @ self.U
        return rho


class Hadamard:
    def __init__(self, n, q):
        self.U = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
        self.U = pad_unitary(self.U, n, q)

    def __call__(self, rho, inverse=False):
        if not inverse:
            rho = self.U @ rho @ self.U.conj().T
        else:
            rho = self.U.conj().T @ rho @ self.U
        return rho


class CRp:
    def __init__(self, n, q, p, theta):
        I = np.eye(2)
        zero_zero = np.zeros((2, 2))
        zero_zero[0, 0] = 1
        one_one = np.zeros((2, 2))
        one_one[1, 1] = 1
        Rp = np.array([[1, 0], [0, np.exp(1j * theta)]], dtype=np.complex128)

        self.U = np.kron(I, zero_zero) + np.kron(Rp, one_one)
        self.U = pad_unitary(self.U, n, [q, p])

    def __call__(self, rho, inverse=False):
        if not inverse:
            rho = self.U @ rho @ self.U.conj().T
        else:
            rho = self.U.conj().T @ rho @ self.U
        return rho


class RGate:
    def __init__(self, n, q, p):
        self.U = np.array(
            [[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1]],
            dtype=np.complex128,
        )
        self.U = pad_unitary(self.U, n, [q, p])

    def __call__(self, rho, inverse=False):
        if not inverse:
            rho = self.U @ rho @ self.U.conj().T
        else:
            rho = self.U.conj().T @ rho @ self.U
        return rho


class GGate:
    def __init__(self, n, q, p, theta):
        U1 = CRp(n, q, p, theta).U
        U2 = RGate(n, q, p).U
        self.U = np.conj(U2).T @ U1

    def __call__(self, rho, inverse=False):
        if not inverse:
            rho = self.U @ rho @ self.U.conj().T
        else:
            rho = self.U.conj().T @ rho @ self.U
        return rho

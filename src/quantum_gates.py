"""Gate definitions: dense n-qubit unitaries acting on batches of density matrices.

RGate/GGate implement the scrambling gates of the improved QFT (iQFT) of
Prosen and Znidaric, PRA 2001.
"""
import numpy as np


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
    U = U.astype(np.complex64)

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
    def __init__(self, n, q, p):
        self.n = n
        self.q = q
        self.p = p

    def __call__(self, rho, inverse=False):
        U = self.get_unitary()
        if not inverse:
            rho = U @ rho @ U.conj().T
        else:
            rho = U.conj().T @ rho @ U
        return rho

    def get_unitary(self):
        U = swap_unitary(self.n, self.q, self.p)
        return U


class Hadamard:
    def __init__(self, n, q):
        self.n = n
        self.q = q

    def __call__(self, rho, inverse=False):
        U = self.get_unitary()
        if not inverse:
            rho = U @ rho @ U.conj().T
        else:
            rho = U.conj().T @ rho @ U
        return rho

    def get_unitary(self):
        U = np.array([[1, 1], [1, -1]], dtype=np.complex64) / np.sqrt(2)
        U = pad_unitary(U, self.n, self.q)
        return U


class CRp:
    def __init__(self, n, q, p, theta):
        self.n = n
        self.q = q
        self.p = p
        self.theta = theta

    def __call__(self, rho, inverse=False):
        U = self.get_unitary()
        if not inverse:
            rho = U @ rho @ U.conj().T
        else:
            rho = U.conj().T @ rho @ U
        return rho

    def get_unitary(self):
        I = np.eye(2)
        zero_zero = np.zeros((2, 2))
        zero_zero[0, 0] = 1
        one_one = np.zeros((2, 2))
        one_one[1, 1] = 1
        Rp = np.array([[1, 0], [0, np.exp(1j * self.theta)]], dtype=np.complex64)

        U = np.kron(I, zero_zero) + np.kron(Rp, one_one)
        U = pad_unitary(U, self.n, [self.q, self.p])

        return U


class RGate:
    def __init__(self, n, q, p):
        self.n = n
        self.q = q
        self.p = p

    def __call__(self, rho, inverse=False):
        U = self.get_unitary()
        if not inverse:
            rho = U @ rho @ U.conj().T
        else:
            rho = U.conj().T @ rho @ U
        return rho

    def get_unitary(self):
        U = np.array(
            [[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1]],
            dtype=np.complex64,
        )
        U = pad_unitary(U, self.n, [self.q, self.p])
        return U


class GGate:
    def __init__(self, n, q, p, theta):
        self.n = n
        self.q = q
        self.p = p
        self.theta = theta

    def __call__(self, rho, inverse=False):
        U = self.get_unitary()
        if not inverse:
            rho = U @ rho @ U.conj().T
        else:
            rho = U.conj().T @ rho @ U
        return rho

    def get_unitary(self):
        U1 = CRp(self.n, self.q, self.p, self.theta).get_unitary()
        U2 = RGate(self.n, self.q, self.p).get_unitary()
        U = np.conj(U2).T @ U1

        return U


# ----------------------------------------------------------------------------
# iQFT gates as defined in the paper (Prosen and Znidaric, PRA 2001).
# Qubit `q` (< p) is the block qubit (control), `p` the target:
#     R_qp = |0><0|_q (x) iY_p + |1><1|_q (x) Z_p  = X_q CX(q,p) Z_p Z_q X_q ,
#     G_qp = R_qp^dagger C_rot(q,p) .
# RGate/GGate above use the block qubit as the *second* argument and differ by a
# factor -Z on it; they are kept unchanged because the stored data were produced with them.
# ----------------------------------------------------------------------------
class RGatePaper:
    def __init__(self, n, q, p):
        self.n = n
        self.q = q
        self.p = p

    def __call__(self, rho, inverse=False):
        U = self.get_unitary()
        if not inverse:
            rho = U @ rho @ U.conj().T
        else:
            rho = U.conj().T @ rho @ U
        return rho

    def get_unitary(self):
        # basis |q p> = |00>, |01>, |10>, |11>
        U = np.array(
            [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]],
            dtype=np.complex64,
        )
        U = pad_unitary(U, self.n, [self.q, self.p])
        return U


class GGatePaper:
    def __init__(self, n, q, p, theta):
        self.n = n
        self.q = q
        self.p = p
        self.theta = theta

    def __call__(self, rho, inverse=False):
        U = self.get_unitary()
        if not inverse:
            rho = U @ rho @ U.conj().T
        else:
            rho = U.conj().T @ rho @ U
        return rho

    def get_unitary(self):
        U1 = CRp(self.n, self.q, self.p, self.theta).get_unitary()   # diagonal, symmetric in q and p
        U2 = RGatePaper(self.n, self.q, self.p).get_unitary()
        U = np.conj(U2).T @ U1

        return U

import numpy as np
from scipy.linalg import expm
from quantum_tools import *
from quantum_gates import pad_unitary, swap_unitary


class NoiseModel:
    def __init__(
        self,
        hermitian_noise=None,
        kraus_map=None,
        delta=0.5,
        concat_kraus=False,
        regenerate=False,
    ):
        self.hermitian_noise = hermitian_noise
        self.kraus_map = kraus_map
        self.delta = delta
        self.concat_kraus = concat_kraus
        self.regenerate = regenerate

    def __call__(self, gate):
        quantum_channel = gate

        if self.hermitian_noise is not None:
            self.hermitian_noise.set_gate(gate)
            noise_channel = self.hermitian_noise
        else:
            noise_channel = IdentityChannel()

        if self.kraus_map is not None:
            self.kraus_map.set_gate(gate)
            noise_channel = DilutedChannel(noise_channel, self.kraus_map, self.delta)

        quantum_channel = ConcatChannel(noise_channel, quantum_channel)

        return quantum_channel

    def initialize(self):
        if self.hermitian_noise is not None:
            self.hermitian_noise.initialize()
        if self.kraus_map is not None:
            self.kraus_map.initialize()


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


class OneLocalHermitianNoise:
    def __init__(self, d=2, eps=0.01):
        self.d = d
        self.n = np.log2(d).astype(int)
        self.eps = eps
        self.initialize()

    def __call__(self, rho):
        rho = self.U @ rho @ self.U.conj().T
        return rho

    def initialize(self):
        A_list = [np.random.normal(0, 1, (2, 2))/(np.sqrt(2)*self.n) for _ in range(self.n)]
        B_list = [np.random.normal(0, 1, (2, 2))/(np.sqrt(2)*self.n) for _ in range(self.n)]
        
        H_list = [(A + 1j * B) for A, B in zip(A_list, B_list)]
        self.H_list = [(H + H.conj().T) / 2 for H in H_list]
        U_list = [expm(-1j * self.eps * H) for H in self.H_list]

        self.U = kron(*U_list)

    def set_eps(self, eps):
        self.eps = eps
        U_list = [expm(-1j * self.eps * H) for H in self.H_list]

        self.U = kron(*U_list)

    def set_gate(self, gate):
        pass


class TwoLocalHermitianNoise:
    def __init__(self, d=2, eps=0.01):
        self.d = d
        self.n = np.log2(d).astype(int)
        self.eps = eps
        self.initialize()

    def __call__(self, rho):
        rho = self.U @ rho @ self.U.conj().T
        return rho

    def initialize(self):
        A_list = [np.random.normal(0, 1 / (2*self.n), (4, 4)) for _ in range(self.n // 2)]
        B_list = [np.random.normal(0, 1 / (2*self.n), (4, 4)) for _ in range(self.n // 2)]

        if self.n % 2 == 1:
            A_list.append(np.random.normal(0, 1 / np.sqrt(2), (2, 2)))
            B_list.append(np.random.normal(0, 1 / np.sqrt(2), (2, 2)))

        H_list = [(A + 1j * B) for A, B in zip(A_list, B_list)]
        self.H_list = [(H + H.conj().T) / 2 for H in H_list]
        U_list = [expm(-1j * self.eps * H) for H in self.H_list]

        self.U = kron(*U_list)

    def set_eps(self, eps):
        self.eps = eps
        self.U = expm(-1j * self.eps * self.H)

    def set_gate(self, gate):
        pass


class NNHermitianNoise:
    def __init__(self, d=2, nn = 1, eps=0.01):
        self.d = d
        self.nn = nn
        self.eps = eps
        
        self.n = np.log2(d).astype(int)
        if self.nn > self.n:
            self.nn = self.n

        self.d_loc = 2**self.nn
        self.initialize()

    def __call__(self, rho):
        rho = self.U @ rho @ self.U.conj().T
        return rho

    def initialize(self):
        
        A_list = [np.random.normal(0, 1 / np.sqrt(self.d_loc*(self.n - self.nn + 1)), (self.d_loc, self.d_loc)) 
                  for _ in range(self.n - self.nn + 1)]
        B_list = [np.random.normal(0, 1 / np.sqrt(self.d_loc*(self.n - self.nn + 1)), (self.d_loc, self.d_loc)) 
                  for _ in range(self.n - self.nn + 1)]

        H_list = [(A + 1j * B) for A, B in zip(A_list, B_list)]
        H_list = [(H + H.conj().T) / 2 for H in H_list]

        self.H = 0

        for i, H in enumerate(H_list):
            I_pre = np.eye(2 ** i)
            I_post = np.eye(2 ** (self.n - i - self.nn))
            self.H += kron(*[I_pre, H, I_post])

        self.U = expm(-1j * self.eps * self.H)

    def set_eps(self, eps):
        self.eps = eps
        self.U = expm(-1j * self.eps * self.H)

    def set_gate(self, gate):
        pass


class GateWiseHermitianNoise:
    def __init__(self, d=2, eps=0.01):
        self.d = d
        self.n = np.log2(d).astype(int)
        self.eps = eps
        self.initialize()

    def __call__(self, rho):
        rho = self.U @ rho @ self.U.conj().T
        return rho

    def initialize(self):

        A_single = np.random.normal(0, 1, (2, 2)) / np.sqrt(2)
        B_single = np.random.normal(0, 1, (2, 2)) / np.sqrt(2)

        H = A_single + 1j * B_single
        self.H_single = (H + H.conj().T) / 2

        self.U_single = expm(-1j * self.eps * self.H_single)

        A_pair = np.random.normal(0, 1, (4, 4)) / 2
        B_pair = np.random.normal(0, 1, (4, 4)) / 2

        H = A_pair + 1j * B_pair
        self.H_pair = (H + H.conj().T) / 2

        self.U_pair = expm(-1j * self.eps * self.H_pair)

    def set_eps(self, eps):
        self.eps = eps
        self.U_single = expm(-1j * self.eps * self.H_single)
        self.U_pair = expm(-1j * self.eps * self.H_pair)

    def set_gate(self, gate):
        if hasattr(gate, "p"):
            target_qubits = [gate.q, gate.p]
        else:
            target_qubits = [gate.q]

        if len(target_qubits) == 1:
            self.U = pad_unitary(self.U_single, self.n, target_qubits)
        else:
            self.U = pad_unitary(self.U_pair, self.n, target_qubits)



class GlobalTwoLocalHermitianNoise:
    def __init__(self, d=2, eps=0.01):
        self.d = d
        self.n = np.log2(d).astype(int)
        self.eps = eps
        self.initialize()

    def __call__(self, rho):
        rho = self.U @ rho @ self.U.conj().T
        return rho

    def initialize(self):
   
        A_list = [np.random.normal(0, 1 / 2, (4, 4)) 
                  for _ in range((self.n*(self.n - 1)) // 2)]
        B_list = [np.random.normal(0, 1 / 2, (4, 4)) 
                  for _ in range((self.n*(self.n - 1)) // 2)]

        H_list = [(A + 1j * B) for A, B in zip(A_list, B_list)]
        H_list = [(H + H.conj().T) / (2*np.sqrt(len(H_list))) for H in H_list]

        self.H = 0

        for i in range(self.n):
            for j in range(i+1, self.n):
                H = H_list.pop(0)
                I_pre = np.eye(2 ** i) 
                I_post = np.eye(2 ** (self.n - i - 2))
                H = kron(*[I_pre, H, I_post])
                if j != i + 1:
                    swap = swap_unitary(self.n, i + 1, j)
                    H = swap @ H @ swap
                
                self.H += H

        self.U = expm(-1j * self.eps * self.H)

    def set_eps(self, eps):
        self.eps = eps
        self.U = expm(-1j * self.eps * self.H)

    def set_gate(self, gate):
        pass


import numpy as np
from scipy.linalg import expm
from itertools import combinations
from functools import reduce

def kron(*args):
    """Sequential Kronecker product of the arguments."""
    return reduce(np.kron, args)

def permutation_unitary(n, sigma):
    """
    Construct the permutation unitary for an n-qubit Hilbert space given a permutation sigma.
    
    sigma is a list of length n where sigma[i] is the new position of qubit i.
    The unitary P acts on computational basis states as:
       P |b_0, b_1, ..., b_{n-1}⟩ = |b_{sigma^{-1}(0)}, b_{sigma^{-1}(1)}, ..., b_{sigma^{-1}(n-1)}⟩.
    (Equivalently, qubit i is moved to position sigma[i].)
    """
    dim = 2**n
    P = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        # Represent i as a binary string of length n.
        bits = list(np.binary_repr(i, width=n))
        bits = [int(b) for b in bits]
        new_bits = [None] * n
        # For each original qubit position, place its bit into the new location.
        for orig in range(n):
            new_pos = sigma[orig]
            new_bits[new_pos] = bits[orig]
        new_index = int("".join(str(b) for b in new_bits), 2)
        P[new_index, i] = 1
    return P

class GlobalKLocalHermitianNoise:
    def __init__(self, d=2, eps=0.01, k=2):
        """
        Parameters:
          d   : The dimension of the full Hilbert space (should equal 2^n).
          eps : The strength parameter.
          k   : Locality of each term (k-local). For example, k=2 for two-qubit terms.
        """
        self.d = d
        self.n = int(np.log2(d))  # Total number of qubits.
        self.eps = eps
        self.k = k
        self.initialize()

    def __call__(self, rho):
        return self.U @ rho @ self.U.conj().T

    def initialize(self):
        # Get all combinations of k qubits out of n (each combination is a tuple of indices in sorted order).
        qubit_combinations = list(combinations(range(self.n), self.k))
        num_terms = len(qubit_combinations)
        
        # Generate random 2^k x 2^k matrices and make them Hermitian.
        A_list = [np.random.normal(0, 1/np.sqrt(2**self.k), (2**self.k, 2**self.k)) for _ in range(num_terms)]
        B_list = [np.random.normal(0, 1/np.sqrt(2**self.k), (2**self.k, 2**self.k)) for _ in range(num_terms)]
        H_list = [A + 1j * B for A, B in zip(A_list, B_list)]
        H_list = [(H + H.conj().T) / (2 * np.sqrt(num_terms)) for H in H_list]
        
        self.H = 0
        for idx, qubits in enumerate(qubit_combinations):
            H_term = H_list[idx]
            # We embed H_term on a contiguous block starting at m, where m is the smallest qubit in the combination.
            m = qubits[0]
            I_pre = np.eye(2**m)
            I_post = np.eye(2**(self.n - m - self.k))
            H_embedded = kron(I_pre, H_term, I_post)
            
            # Now, the embedded operator acts on qubits m, m+1, ..., m+k-1.
            # We want it to act on the qubits in the tuple "qubits" (which might not be contiguous).
            # To do this we construct a permutation sigma for all n qubits.
            # The idea is to remap the contiguous block indices [m, m+1, ..., m+k-1] to the desired positions in "qubits".
            # For indices in the block, set: sigma[m+j] = qubits[j] for j=0,...,k-1.
            # (Since qubits is sorted, qubits[0] == m already, so that entry is fixed.)
            sigma = list(range(self.n))  # start with the identity permutation
            for j in range(self.k):
                sigma[m + j] = qubits[j]
            # For the remaining indices (those not in the contiguous block),
            # assign them to the positions not occupied by the target "qubits" in an order-preserving way.
            block_indices = set(range(m, m + self.k))
            remaining_positions = sorted(set(range(self.n)) - block_indices)
            remaining_targets = sorted(set(range(self.n)) - set(qubits))
            for pos, target in zip(remaining_positions, remaining_targets):
                sigma[pos] = target
            
            # Build the full permutation unitary and apply it.
            P = permutation_unitary(self.n, sigma)
            H_embedded = P @ H_embedded @ P.conj().T
            self.H += H_embedded
        
        # Exponentiate to get the overall unitary.
        self.U = expm(-1j * self.eps * self.H)

    def set_eps(self, eps):
        self.eps = eps
        self.U = expm(-1j * self.eps * self.H)

    def set_gate(self, gate):
        pass


class CliffordNoise:
    def __init__(self, d=2, eps=0.01):
        self.d = d
        self.n = np.log2(d).astype(int)
        self.eps = eps
        self.initialize()

    def __call__(self, rho):
        rho = self.U @ rho @ self.U.conj().T
        return rho

    def initialize(self):

        A_single = np.random.normal(0, 1, (2, 2)) / np.sqrt(2)
        B_single = np.random.normal(0, 1, (2, 2)) / np.sqrt(2)

        H = A_single + 1j * B_single
        self.H_single = (H + H.conj().T) / 2

        self.U_single = expm(-1j * self.eps * self.H_single)

        A_pair = np.random.normal(0, 1, (4, 4)) / np.sqrt(4)
        B_pair = np.random.normal(0, 1, (4, 4)) / np.sqrt(4)

        H = A_pair + 1j * B_pair
        self.H_pair = (H + H.conj().T) / 2

        self.U_pair = expm(-1j * self.eps * self.H_pair)

    def set_eps(self, eps):
        self.eps = eps
        self.U_single = expm(-1j * self.eps * self.H_single)
        self.U_pair = expm(-1j * self.eps * self.H_pair)

    def set_gate(self, gate):
        if hasattr(gate, "p"):
            target_qubits = [gate.q, gate.p]
        else:
            target_qubits = [gate.q]

        if len(target_qubits) == 1:
            self.U = pad_unitary(self.U_single, self.n, target_qubits)
        else:
            self.U = pad_unitary(self.U_pair, self.n, target_qubits)


class NonMarkovianNoise:
    def __init__(self, d=2, alpha=0.01, beta=0.01, rank=1):
        self.d = d
        self.alpha = alpha
        self.beta = beta
        self.rank = rank
        self.initialize()

    def __call__(self, rho):
        rho = self.U @ rho @ self.U.conj().T
        return rho

    def initialize(self):
        A1 = np.random.normal(
            0, 1 / np.sqrt(self.d), (self.d, self.d)
        ) + 1j * np.random.normal(0, 1 / np.sqrt(self.d), (self.d, self.d))
        H1 = (A1 + A1.conj().T) / 2
        self.U1 = expm(-1j * self.alpha * H1)
        self.U1 = np.kron(self.U1, np.eye(self.d * self.rank))

        A2 = np.random.normal(
            0, 1 / np.sqrt(self.d * self.rank), (self.d * self.rank, self.d * self.rank)
        ) + 1j * np.random.normal(
            0, 1 / np.sqrt(self.d * self.rank), (self.d * self.rank, self.d * self.rank)
        )
        H2 = (A2 + A2.conj().T) / 2
        self.U2 = expm(-1j * self.beta * H2)

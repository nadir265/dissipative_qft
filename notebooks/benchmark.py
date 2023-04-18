import sys

sys.path.insert(0, "../src/")

import numpy as np
import matplotlib.pyplot as plt
import pickle
import qiskit as qk
from qiskit.circuit.library import QFT as QFT_qiskit
from qiskit.quantum_info import Operator

from quantum_algorithms import *
from quantum_gates import *
from noise_models import *
from quantum_tools import *

from tqdm.notebook import tqdm
from math import ceil
from copy import copy, deepcopy
from scipy.optimize import curve_fit

np.set_printoptions(precision=4)
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import warnings


@profile
def qft_vs_iqft(n=None, noise_model=None, N=1000):
    d = 2**n
    qft_ideal = QFT(n)
    iqft = IQFT(n, noise_model)

    state = generate_haar(N, d)
    state1 = qft_ideal(state)
    state3 = iqft(state)
    fid_list2 = np.sqrt(echo_fidelity(state1, state3))

    fid_mean2 = np.mean(fid_list2)
    fid_std2 = np.std(fid_list2)

    return fid_mean2, fid_std2


def curve(delta):
    def f(n, a, b, c):
        return np.exp(-(delta**2) * (a * n**3 + b * n**2 + c * n))

    return f


np.random.seed(42)

n_start = 7
n_stop = 7

num_qubits = np.arange(n_start, n_stop + 1)
fid_list1 = []
std_list1 = []

fid_list2 = []
std_list2 = []
N = 1000

for n in tqdm(num_qubits):
    d = 2**n
    (
        fid_qft,
        std_qft,
    ) = qft_vs_iqft(
        n=n,
        noise_model=NoiseModel(
            hermitian_noise=HermitianNoise(d=d, delta=0.04),
            kraus_map=KrausMap(
                d=d,
                rank=2,
            ),
            p=0.005,
        ),
        N=N,
    )

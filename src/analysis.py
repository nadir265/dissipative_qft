import numpy as np
from quantum_algorithms import QFT, IQFT
from noise_models import HermitianNoise, KrausMap, NoiseModel, NoiselessSwapNoiseModel
from quantum_tools import echo_fidelity, generate_haar


def curve(delta, include_cubic = True):
    if include_cubic:
        def f(n, a, b, c):
            return np.exp(-delta**2*(a*n**3 + b*n**2 + c*n))
    else:
        def f(n, b, c):
            return np.exp(-delta**2*(b*n**2 + c*n))
    return f


def qft_vs_iqft(n=None, noise_model=None, N=None, square_root=False, log=False):
    d = 2**n
    qft_ideal = QFT(n)
    iqft_ideal = IQFT(n, verbose=False)
    qft = QFT(n, noise_model)
    iqft = IQFT(n, noise_model, verbose=False)

    state = generate_haar(N, d)
    state_ideal_qft = qft_ideal(state)
    state_qft = qft(state)
    fid_list_qft = echo_fidelity(state_ideal_qft, state_qft)
    del state_qft

    state_ideal_iqft = iqft_ideal(state)
    state_iqft = iqft(state)
    fid_list_iqft = echo_fidelity(state_ideal_iqft, state_iqft)

    if square_root:
        fid_list_qft = np.sqrt(fid_list_qft)
        fid_list_iqft = np.sqrt(fid_list_iqft)

    if log:
        fid_list_qft = np.log(fid_list_qft)
        fid_list_iqft = np.log(fid_list_iqft)

    fid_mean_qft = np.mean(fid_list_qft)
    fid_std_qft = np.std(fid_list_qft)
    fid_mean_iqft = np.mean(fid_list_iqft)
    fid_std_iqft = np.std(fid_list_iqft)

    return fid_mean_qft, fid_std_qft, fid_mean_iqft, fid_std_iqft


class Runner:

    def __init__(self, eps, delta, n, N, rank=1):
        self.eps = eps
        self.delta = delta
        self.n = n
        self.N = N
        self.d = 2**n
        self.noise_model = NoiseModel(
            hermitian_noise=HermitianNoise(d=self.d, eps=self.eps),
            kraus_map=KrausMap(
                d=self.d,
                rank=rank,
            ),
            delta=self.delta,
        )

    def __call__(self):
        fid_qft_mean, fid_qft_std, fid_iqft_mean, fid_iqft_std = qft_vs_iqft(
            n=self.n, noise_model=self.noise_model, N=self.N
        )

        return fid_qft_mean, fid_qft_std, fid_iqft_mean, fid_iqft_std

    def set_eps(self, eps):
        self.noise_model.hermitian_noise.set_eps(eps)

    def set_delta(self, delta):
        self.noise_model.delta = delta


class RunnerNoiselessSwaps(Runner):

    def __init__(self, eps, delta, n, N, rank=1):
        self.eps = eps
        self.delta = delta
        self.n = n
        self.N = N
        self.d = 2**n
        self.noise_model = NoiselessSwapNoiseModel(
            hermitian_noise=HermitianNoise(d=self.d, eps=self.eps),
            kraus_map=KrausMap(
                d=self.d,
                rank=rank,
            ),
            delta=self.delta,
        )

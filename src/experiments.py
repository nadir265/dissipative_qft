"""Simulation drivers used to produce the data of Figs. 2-5.

The logic of every function and class is that of the notebooks that produced
the data in Data/ (see README.md); only names were changed and dead code removed.

Notation: in the code `eps` is the coherent noise strength delta of the paper
and `delta` is the dissipative weight kappa of the paper.
"""
import numpy as np

from quantum_algorithms import QFT, IQFT, QFTPaper, IQFTPaper
from noise_models import HermitianNoise, KrausMap, NoiseModel, NoiselessSwapNoiseModel
from quantum_tools import echo_fidelity, generate_haar, generate_state


# ----------------------------------------------------------------------------
# Figs. 2 and 3: average fidelity of QFT and iQFT for a given noise model
# ----------------------------------------------------------------------------
def qft_vs_iqft(n=None, noise_model=None, N=None, square_root=False, log=False, qft_class=QFT, iqft_class=IQFT):
    """Mean and std (over N Haar-random inputs) of the fidelity of QFT and iQFT.

    The same noise_model object is used for both circuits. Its random matrices
    are drawn when it is constructed (and redrawn at every gate if resample=True).
    qft_class, iqft_class: QFT, IQFT (stored v5 data) or QFTPaper, IQFTPaper (gate order of the paper).
    """
    d = 2**n
    qft_ideal = qft_class(n)
    iqft_ideal = iqft_class(n, verbose=False)
    qft = qft_class(n, noise_model)
    iqft = iqft_class(n, noise_model, verbose=False)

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


class FidelityRunner:
    """Fig. 3: one realisation of static unitary noise (eps) + Kraus noise (delta).

    The defaults reproduce the stored v5 data of Fig. 3 (noisy final SWAPs, rank-1 Kraus map
    fixed during the circuit, noise before each gate, gate also in the Kraus branch, IQFT).
    The model of the paper is noiseless_swaps=True, noise_after_gate=True,
    gate_in_kraus_branch=False, qft_class=QFTPaper, iqft_class=IQFTPaper; kraus_resample=True redraws the Kraus map
    at every gate, the case in which Eq. (avg_fid_exact) is exact.
    """

    def __init__(self, eps, delta, n, N, rank=1, noiseless_swaps=False, noise_after_gate=False,
                 gate_in_kraus_branch=True, kraus_resample=False, qft_class=QFT, iqft_class=IQFT):
        self.eps = eps
        self.delta = delta
        self.n = n
        self.N = N
        self.d = 2**n
        self.qft_class = qft_class
        self.iqft_class = iqft_class
        model = NoiselessSwapNoiseModel if noiseless_swaps else NoiseModel
        self.noise_model = model(
            hermitian_noise=HermitianNoise(d=self.d, eps=self.eps),
            kraus_map=KrausMap(
                d=self.d,
                rank=rank,
                resample=kraus_resample,
            ),
            delta=self.delta,
            noise_after_gate=noise_after_gate,
            gate_in_kraus_branch=gate_in_kraus_branch,
        )

    def __call__(self):
        fid_qft_mean, fid_qft_std, fid_iqft_mean, fid_iqft_std = qft_vs_iqft(
            n=self.n, noise_model=self.noise_model, N=self.N, qft_class=self.qft_class, iqft_class=self.iqft_class
        )

        return fid_qft_mean, fid_qft_std, fid_iqft_mean, fid_iqft_std

    def set_eps(self, eps):
        self.noise_model.hermitian_noise.set_eps(eps)

    def set_delta(self, delta):
        self.noise_model.delta = delta


# ----------------------------------------------------------------------------
# Fig. 4: crossover kappa_star(delta) where F_QFT = F_iQFT (bisection in kappa)
# ----------------------------------------------------------------------------
class CrossingRunner:
    """One realisation of the noise and one fixed set of N input states."""

    def __init__(self, eps, delta, n, N, rank=1):
        self.eps = eps
        self.delta = delta
        self.n = n
        self.N = N
        self.d = 2**n
        self.noise_model = NoiselessSwapNoiseModel(
            hermitian_noise=HermitianNoise(d=self.d, eps=self.eps),
            kraus_map=KrausMap(d=self.d, rank=rank),
            delta=self.delta,
        )
        self.refresh_state()

    def refresh_state(self):
        self.state = generate_state(self.N, self.d)

    def __call__(self):
        qft_ideal = QFT(self.n)
        qft_noisy = QFT(self.n, self.noise_model)

        iqft_ideal = IQFT(self.n)
        iqft_noisy = IQFT(self.n, self.noise_model)

        state_qft_ideal = qft_ideal(self.state)
        state_qft_noisy = qft_noisy(self.state)
        # NB: the iQFT is fed with the ideal QFT output (also a Haar-random state).
        state_iqft_ideal = iqft_ideal(state_qft_ideal)
        state_iqft_noisy = iqft_noisy(state_qft_ideal)

        fid_qft = echo_fidelity(state_qft_ideal, state_qft_noisy)
        fid_iqft = echo_fidelity(state_iqft_ideal, state_iqft_noisy)

        fid_qft_mean = np.mean(fid_qft)
        fid_qft_std = np.std(fid_qft)

        fid_iqft_mean = np.mean(fid_iqft)
        fid_iqft_std = np.std(fid_iqft)

        return fid_qft_mean, fid_qft_std, fid_iqft_mean, fid_iqft_std

    def set_eps(self, eps):
        self.eps = eps
        self.noise_model.hermitian_noise.set_eps(eps)

    def set_delta(self, delta):
        self.delta = delta
        self.noise_model.delta = delta


def cross_over(runner):
    """True if the QFT has the higher mean fidelity."""
    fid_qft_mean, fid_qft_std, fid_iqft_mean, fid_iqft_std = runner()
    return fid_qft_mean > fid_iqft_mean


def theoretical_kappa_star(eps, n, A=0.4, B=0.121, C=1.477):
    """Rough prediction of kappa_star, used only to centre the bisection window.

    A, B, C are old fit values; the result does not depend on them as long as
    the crossing lies inside the (expanded) window.
    """
    coef = 2 * (A * n + (B - C)) / (1 - 1 / n)
    return 1 - np.exp(-coef * eps**2)


def bisection_kappa_star(runner, eps, delta_start=None, delta_end=None, tol=1e-3, window_factor=0.5):
    """kappa_star for coherent strength eps; None if no sign change is found."""
    runner.refresh_state()
    runner.set_eps(eps)

    delta_th = theoretical_kappa_star(eps, runner.n)
    if delta_start is None or delta_end is None:
        delta_start = max(0.0, (1 - window_factor) * delta_th)
        delta_end = min(0.6, (1 + window_factor) * delta_th)

    runner.set_delta(delta_start)
    start_check = cross_over(runner)
    runner.set_delta(delta_end)
    end_check = cross_over(runner)

    if start_check == end_check:
        expansion_factors = [2.0, 4.0, 8.0]
        found_bracket = False
        for factor in expansion_factors:
            delta_start = max(0.0, delta_th / factor)
            delta_end = min(0.6, delta_th * factor)
            runner.set_delta(delta_start)
            start_check = cross_over(runner)
            runner.set_delta(delta_end)
            end_check = cross_over(runner)
            if start_check != end_check:
                found_bracket = True
                break
        if not found_bracket:
            return None

    while abs(delta_end - delta_start) > tol:
        delta = (delta_start + delta_end) / 2
        runner.set_delta(delta)
        if not cross_over(runner):
            delta_start = delta
        else:
            delta_end = delta
    return delta


# ----------------------------------------------------------------------------
# Fig. 5: contour F = threshold in the (kappa, delta) plane, for one circuit
# ----------------------------------------------------------------------------
class ContourRunner:
    """Average fidelity of QFT (use_improved=False) or iQFT (True).

    N states in total, split over `reps` independent noise realisations.
    """

    def __init__(self, eps, delta, n, N, reps, use_improved, rank=1):
        self.eps = eps
        self.delta = delta
        self.n = n
        self.N = N
        self.reps = reps
        self.d = 2**n
        self.noise_model = NoiselessSwapNoiseModel(
            hermitian_noise=HermitianNoise(d=self.d, eps=self.eps),
            kraus_map=KrausMap(d=self.d, rank=rank),
            delta=self.delta,
        )

        self.use_improved = use_improved

    def run(self):
        N = self.N // self.reps
        # QFT and iQFT implement the same unitary, so QFT(n) is the ideal reference for both.
        ideal = QFT(self.n)

        fid_list = []
        fid_std_list = []

        for _ in range(self.reps):
            self.noise_model.initialize()

            if self.use_improved:
                noisy = IQFT(self.n, self.noise_model)
            else:
                noisy = QFT(self.n, self.noise_model)

            state = generate_state(N, self.d)

            state_ideal = ideal(state)
            state_noisy = noisy(state)

            fid = echo_fidelity(state_ideal, state_noisy)

            fid_mean = np.mean(fid)
            fid_std = np.std(fid)

            fid_list.append(fid_mean)
            fid_std_list.append(fid_std)

        fid_mean = np.mean(fid_list)
        fid_std = np.std(fid_list) / np.sqrt(self.reps)
        return fid_mean, fid_std

    def set_eps(self, eps):
        self.noise_model.hermitian_noise.set_eps(eps)

    def set_delta(self, delta):
        self.noise_model.delta = delta


def bisection_eps_threshold(runner, eps_start, eps_end, delta, threshold, tol=1e-5):
    """Coherent strength eps at which F = threshold, for fixed kappa = delta."""
    runner.set_eps(eps_start)
    runner.set_delta(delta)
    fid_mean, fid_std = runner.run()
    start_check = fid_mean < threshold

    runner.set_eps(eps_end)
    fid_mean, fid_std = runner.run()
    end_check = fid_mean < threshold

    if start_check == end_check:
        return None, None, None

    while abs(eps_end - eps_start) > tol:
        eps = (eps_start + eps_end) / 2
        runner.set_eps(eps)

        fid_mean, fid_std = runner.run()
        if fid_mean < threshold:
            eps_start = eps
        else:
            eps_end = eps
    return eps, fid_mean, fid_std


def contour(n, eps_start, eps_end, delta_step, threshold, N, reps, use_improved=False, tol=1e-5, verbose=False):
    """Walk along kappa = 0, delta_step, 2 delta_step, ... until the contour reaches eps = 0.

    Returns [eps_list, fid_mean_list, fid_std_list, fid_std_list, delta_list]
    (the std list is returned twice; this is the layout of the stored data).
    """
    eps_list = []
    fid_mean_list = []
    fid_std_list = []
    delta_list = []

    eps = eps_start
    delta = 0
    while eps != 0:
        runner = ContourRunner(0, 0, n, N, reps, use_improved=use_improved)

        eps, fid, fid_std = bisection_eps_threshold(
            runner=runner,
            eps_start=eps_start,
            eps_end=eps_end,
            delta=delta,
            threshold=threshold,
            tol=tol,
        )

        delta_list.append(delta)

        if eps is None:
            eps = 0

        eps_list.append(eps)
        fid_mean_list.append(fid)
        fid_std_list.append(fid_std)
        if verbose:
            print(eps, fid, fid_std, delta)

        delta += delta_step
        eps_start = eps

    return eps_list, fid_mean_list, fid_std_list, fid_std_list, delta_list

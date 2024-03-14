import numpy as np
import tensorflow as tf
from scipy.linalg import sqrtm


def channel_spectrum(super_operator, use_coords=True, keep_unity=True, tol=1e-4):
    eig, _ = np.linalg.eig(super_operator)

    if not keep_unity:
        mask = np.abs(tf.math.real(eig) - 1) > tol
        eig = eig[mask]

    if use_coords:
        x = np.real(eig)
        y = np.imag(eig)
        eig = np.concatenate((x.reshape(-1, 1), y.reshape(-1, 1)), axis=1)

    return eig

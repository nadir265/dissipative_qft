"""Figure style in the spirit of the journal Quantum (colour-blind-safe palette).

QFT and iQFT keep fixed colours in every figure. The pair (vermillion, Quantum violet) is separated
by Delta E_OK >= 29 (x100) for normal vision, protanopia, deuteranopia and tritanopia.
Ordered quantities such as the number of qubits n use a single-hue sequential ramp (violet, light -> dark),
not the categorical cycle.
"""
import numpy as np
import matplotlib.pyplot as plt
from cycler import cycler

QUANTUM_COLORS = [
    '#53257F',  # Quantum violet
    '#E69F00',  # amber
    '#009E73',  # bluish green
    '#56B4E9',  # sky blue
    '#D55E00',  # vermillion
    '#555555',  # Quantum gray
]
QFT_COLOR = '#D55E00'
IQFT_COLOR = '#53257F'
GRAY = '#555555'


RC = {
    'axes.prop_cycle': cycler(color=QUANTUM_COLORS),
    'axes.edgecolor': '#555555',
    'axes.labelcolor': '#333333',
    'xtick.color': '#555555',
    'ytick.color': '#555555',
    'grid.color': '#E0E0E0',
    'grid.linestyle': '--',
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'font.size': 14,
    'legend.frameon': False,
    'mathtext.fontset': 'cm',
    # Computer Modern everywhere, so that text and mathematics match the paper
    'font.family': 'serif',
    'font.serif': ['cmr10', 'Computer Modern Roman', 'DejaVu Serif'],
    'axes.formatter.use_mathtext': True,
    'axes.unicode_minus': False,
}


def apply():
    plt.rcParams.update(RC)


def style():
    """Context manager: `with style(): ...` (leaves the global rcParams untouched)."""
    return plt.rc_context(RC)


# --- sequential ramp (OKLCh, hue of Quantum violet) ---------------------------------------------
def _srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055)**2.4)


def _lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c**(1 / 2.4) - 0.055)


_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def _hex_to_oklab(h):
    rgb = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return _M2 @ np.cbrt(_M1 @ _srgb_to_lin(rgb))


def _oklab_to_hex(lab):
    lms = np.linalg.solve(_M2, lab)**3
    rgb = _lin_to_srgb(np.linalg.solve(_M1, lms))
    return '#' + ''.join(f'{int(round(255 * v)):02X}' for v in rgb)


def _in_gamut(lab):
    lms = np.linalg.solve(_M2, lab)**3
    rgb = np.linalg.solve(_M1, lms)
    return np.all(rgb >= -1e-6) and np.all(rgb <= 1 + 1e-6)


def sequential(k, base=IQFT_COLOR, L_light=0.80, L_dark=0.27):
    """k colours of the hue of `base`, light -> dark.

    Chroma is that of `base`, reduced only as much as needed to stay inside the sRGB gamut,
    so that every step keeps the hue of the base colour.
    """
    _, a, b = _hex_to_oklab(base)
    C, hue = np.hypot(a, b), np.arctan2(b, a)
    out = []
    for L in np.linspace(L_light, L_dark, k):
        lo, hi = 0.0, C
        for _ in range(40):            # largest in-gamut chroma <= C
            mid = (lo + hi) / 2
            if _in_gamut(np.array([L, mid * np.cos(hue), mid * np.sin(hue)])):
                lo = mid
            else:
                hi = mid
        out.append(_oklab_to_hex(np.array([L, lo * np.cos(hue), lo * np.sin(hue)])))
    return out


def fixed_layout(fig, left=1.05, right=0.25, bottom=0.8, top=0.45):
    """Fixed margins in inches around the axes.

    Save afterwards WITHOUT bbox_inches='tight': then every figure with the same figsize has the
    same page size and the same axes box, with or without a ylabel (panels of one figure align).
    """
    w, h = fig.get_size_inches()
    fig.subplots_adjust(left=left / w, right=1 - right / w, bottom=bottom / h, top=1 - top / h)

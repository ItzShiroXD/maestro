"""What finished game music measures like, by role. Used by the mastering stage and by the analyzer.

`bands` are dB relative to the whole track, per band of BANDS. They blend a survey of 48 game tracks
(calm and boss, produced and synthesized) and are deliberately loose: `slack` dB either way is style, not error.
Loudness: consoles and PC games usually sit around -16 to -24 LUFS overall; these leave headroom for effects.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .dsp import SR, fast_size

BANDS = ((0, 60), (60, 120), (120, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000))
BAND_NAMES = ('sub', 'bass', 'warmth', 'low mid', 'mid', 'upper mid', 'presence', 'brilliance', 'air')


class Profile(NamedTuple):
    lufs: float
    range: tuple          # loudness range in LU that suits the role
    bands: tuple
    slack: float = 3.0
    glue: float = 0.6     # bus compression: little for calm music, whose swells are the point


PROFILES = {
    #                    LUFS   range     sub  bass  warm lowmid mid  upper pres brill air
    'ambient': Profile(-23.0, (1, 9),   (-14,  -8,  -6.5, -6.5, -8.0, -14, -20, -28, -36), 4.5, 0.2),
    'calm':    Profile(-18.0, (4, 13),  (-16,  -8.5, -7.0, -6.0, -6.0, -13, -19, -28, -36), 3.5, 0.3),
    'explore': Profile(-16.5, (4, 11),  (-14,  -7.5, -7.5, -6.5, -6.5, -12, -17.5, -25, -32), 3.0, 0.5),
    'town':    Profile(-16.5, (3, 9),   (-16,  -8.0, -7.5, -6.0, -6.5, -11, -16, -23, -29), 3.0, 0.5),
    'tension': Profile(-18.0, (4, 15),  (-9,   -6.0, -7.5, -8.0, -8.5, -13, -17, -23, -29), 4.0, 0.4),
    'battle':  Profile(-14.5, (3, 9),   (-11,  -6.0, -8.5, -8.5, -8.0, -10, -13, -18, -21), 2.5, 0.9),
    'boss':    Profile(-14.0, (3, 11),  (-10.5, -6.0, -8.5, -9.0, -8.0, -10, -12.5, -17, -19.5), 2.5, 0.8),
    'victory': Profile(-15.0, (2, 12),  (-14,  -8.0, -8.0, -7.0, -7.0, -10, -14, -20, -25), 3.0, 0.6),
}


def balance(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Energy per band in dB relative to the total."""
    x = np.atleast_2d(x)
    n = fast_size(x.shape[-1])
    f = np.fft.rfftfreq(n, 1 / sr)
    p = (np.abs(np.fft.rfft(x, n, axis=-1)) ** 2).sum(axis=0)
    c = np.concatenate([[0.0], np.cumsum(p)])
    e = np.array([c[np.searchsorted(f, b)] - c[np.searchsorted(f, a)] for a, b in BANDS])
    return 10 * np.log10(np.maximum(e / max(e.sum(), 1e-30), 1e-9))

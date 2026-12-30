"""Maestro 1.0's module name, played by the 2.0 engine.

Scripts written for 1.0 (`from maestro_engine import Mix, strings, ...`) run unchanged and get the new instruments,
desk and limiter. They will sound different: to rebuild a track exactly as it shipped, use the 1.0 engine it was
made with. New work should start from `from maestro2 import *` instead.

1.0's instruments returned one channel, so these do too. If a script only hands its sounds to `Mix.add`, set
`maestro_engine.WIDE = True` before it plays: sections then keep their stereo width.
"""
from __future__ import annotations

import functools

import numpy as np

import maestro2 as _m
from maestro2 import (SR, Mix, encode_audio, hz, lfo, metrics, midi_hz, place,        # noqa: F401
                      shaped_noise, write_wav)

WIDE = False


def _t(seconds, sr=SR):
    return np.arange(int(round(seconds * sr))) / sr


def _env(t, attack, hold, release):
    return _m._env(t, attack, hold, release)


def _classic(name):
    fn = getattr(_m, name)

    @functools.wraps(fn)
    def play(*args, **kw):
        x = fn(*args, **kw)
        if WIDE or x.ndim == 1:
            return np.array(x, dtype=np.float64)
        one = (x[0] + x[1]).astype(np.float64)
        power = float((x.astype(np.float64) ** 2).sum())
        return one * min(1.0, np.sqrt(power / max(float((one ** 2).sum()), 1e-30)))
    return play


strings, spicc, celesta, harp, piano, bass_pluck, flute, choir, horn, drum, rim, shaker, cymbal = map(_classic, (
    'strings', 'spicc', 'celesta', 'harp', 'piano', 'bass_pluck', 'flute', 'choir', 'horn', 'drum', 'rim', 'shaker',
    'cymbal'))

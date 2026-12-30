"""Maestro 3.0 percussion and dramatic effects.

Velocity-sensitive articulations (rimshot crack on hard snare `X`, soft wire ghost on `o`),
hi-hat choke group support (`CHOKE_GROUPS`), deep tuned taiko/timpani, and `cinematic_drop`.
"""
from __future__ import annotations

import numpy as np

from .core import banded, ctl, modal, phase, ramp, read, rng_for, section, shape_with, table, up, voice, wander
from .dsp import SR, ahr, lp_gain, saturate, sweep, tube_saturate
from .voices import _brass_tables, _ends, _n


def _hard(vel: float) -> float:
    """0.5 (a brush of the stick) .. 1.25 (everything), 1.0 at the nominal 0.8."""
    return 0.5 + 0.625 * vel


def skin(n, f, rng, *, drop=0.6, fall=0.03, decay=5.0, tones=((1, 1.0), (1.59, .5), (2.14, .25), (2.65, .15)),
         spread=1.0, attack=0.0012):
    """A struck membrane: the pitch starts high and settles, upper modes die sooner. Mono."""
    t = np.arange(n) / SR
    f = f * 2 ** (rng.normal(0, 8) / 1200)
    turns = 2 * np.pi * f * (t + drop * fall * (1 - np.exp(-t / fall)))
    out = np.zeros(n)
    for i, (r, a) in enumerate(tones):
        out += a * rng.uniform(0.85, 1.15) * np.sin(r * turns) * np.exp(-t * decay * (1 + spread * 1.1 * i))
    return out * np.clip(t / attack, 0, 1)


def _plate(n, rng, low, high, count, decay, tilt=0.5):
    """Dense inharmonic metal: random modes, higher ones quieter and shorter. Stereo."""
    f = np.sort(np.exp(rng.uniform(np.log(low), np.log(high), count)))
    return modal(n, [(x, rng.uniform(0.4, 1.0) * (low / x) ** tilt, decay * (0.5 + 1.2 * (x / high)) * rng.uniform(0.7, 1.4))
                     for x in f], rng, 0.8, 0.0008) / np.sqrt(count)


def _both(x):
    return np.stack([x, x])


# ----------------------------------------------------------------------------------------- the 1.0 names

@voice('drum')
def drum(f=70.0, dur=0.9, tone=0.5, seed=1, vel=0.8, variant=0):
    """Orchestral drum at any pitch: 45-60 Hz war drum, 70-110 tom, 120+ field drum. `tone` = length of ring."""
    n, rng, k = _n(dur), rng_for('drum', round(f, 1), seed, variant), _hard(vel)
    body = skin(n, f, rng, drop=1.5, fall=0.018, decay=1 / (0.16 + 0.22 * tone))
    out = _both(saturate(body, 1.2) * 0.95)
    out += banded(n, rng, [(80, 700, 0.30, 45), (700, 3000 * k, 0.16 * k ** 2, 75), (3000, 9000, 0.04 * k ** 3, 130)])
    return _ends(out, 0.08)


@voice('drum')
def rim(seed=2, vel=0.8, variant=0):
    """Stick across the rim: dry clicks, tension, waltz backbeats."""
    n, rng, k = _n(0.2), rng_for('rim', seed, variant), _hard(vel)
    out = modal(n, [(412, .6, 38), (870, .35, 55), (1740, .55 * k, 75), (2900, .30 * k, 110), (4400, .15 * k, 150)],
                rng, 0.3, 0.0003)
    return _ends(out + banded(n, rng, [(1500, 8000, 0.30 * k, 160)], 0.0002), 0.03)


@voice('drum')
def shaker(seed=3, vel=0.8, variant=0, dur=0.11):
    """Seeds in a gourd: gentle movement without weight."""
    n, rng = _n(dur), rng_for('shaker', seed, variant)
    t = np.arange(n) / SR
    out = banded(n, rng, [(4200, 13000, 0.5, 0.0), (2500, 5000, 0.12, 0.0)], 0.0001)
    return _ends(out * (t / 0.022 * np.exp(1 - t / 0.022)) ** 1.5 * _hard(vel), 0.02)


@voice('drum')
def cymbal(dur=3.0, seed=4, vel=0.8, variant=0):
    """Crash. The low wash outlives the bright splash, as real bronze does."""
    n, rng, k = _n(dur), rng_for('cymbal', seed, variant), _hard(vel)
    s = 3.0 / dur
    out = banded(n, rng, [(300, 1200, .10, 1.4 * s), (1200, 4000, .20, 1.7 * s), (4000, 9000, .26 * k, 2.4 * s),
                          (8000, 17000, .22 * k ** 2, 4.0 * s), (2000, 14000, .26 * k ** 2, 22)], 0.0014)
    out += 1.35 * _plate(n, rng, 380, 9500, 62, 2.4 * s, 0.24)
    return _ends(out, min(0.5, dur * 0.3))


# --------------------------------------------------------------------------------------------- drum kit

@voice('drum')
def kick(style='rock', dur=0.5, vel=0.8, variant=0):
    """`style`: 'soft' (felt, chill), 'rock', 'metal' (clicky, fast), 'electro' (long, deep), 'orch' (concert)."""
    f, drop, fall, decay, click, drive = {
        'soft': (52, 1.2, 0.030, 8.5, 0.05, 0.9), 'rock': (60, 2.6, 0.020, 9.0, 0.24, 1.7),
        'metal': (65, 3.2, 0.014, 12.0, 0.52, 2.4), 'electro': (44, 5.0, 0.034, 5.5, 0.10, 1.6),
        'orch': (41, 0.9, 0.040, 3.6, 0.07, 1.1)}[style]
    n, rng, k = _n(dur if style != 'orch' else max(dur, 1.3)), rng_for('kick', style, variant), _hard(vel)
    x = saturate(skin(n, f, rng, drop=drop, fall=fall, decay=decay, tones=((1, 1.0), (1.6, .16))), drive)
    x += banded(n, rng, [(60, 320, 0.24, 55), (1800, 6200, click * k ** 2, 220), (400, 1500, click * 0.5 * k, 120)],
                0.0004, False)[0]
    return _ends(x, 0.06)


@voice('drum')
def snare(dur=0.38, snares=0.6, tone=190.0, vel=0.8, variant=0):
    """Snare drum with velocity layers: `X` (>=.92) adds rimshot crack; `o` (<=.55) plays soft ghost wires."""
    n, rng, k = _n(dur), rng_for('snare', variant), _hard(vel)
    body_g = 0.84 if vel >= 0.6 else 0.45
    out = _both(skin(n, tone, rng, drop=0.5, fall=0.012, decay=18.5, tones=((1, 1.0), (1.72, .7), (2.5, .35))) * body_g)
    out += banded(n, rng, [(900, 4500, .56 * snares, 16.5), (3500, 12000, .44 * snares * k, 22.0),
                           (1500, 9500, .62 * k ** 2, 115)], 0.0003)
    # Authentic rimshot ring + wood-on-hoop crack on accented `X` strokes.
    if vel >= 0.92:
        rim_s = modal(n, [(tone * 2.18, 0.34, 24), (860, 0.28, 34), (1780, 0.32, 65), (3200, 0.18, 105)],
                      rng, 0.22, 0.00025)
        out += rim_s * ((vel - 0.88) * 3.5)
    return _ends(out, 0.05)


@voice('drum')
def brush(dur=0.3, vel=0.8, variant=0):
    """Wire brush on a snare: lounge, rain, small hours."""
    n, rng = _n(dur), rng_for('brush', variant)
    t = np.arange(n) / SR
    out = banded(n, rng, [(1200, 7500, 0.5, 0.0)], 0.0001) * np.clip(t / 0.012, 0, 1) * np.exp(-t / (dur * 0.24))
    return _ends(out + _both(skin(n, 180, rng, decay=30) * 0.10), 0.05)


@voice('drum')
def hat(open=0.0, vel=0.8, variant=0):
    """Hi-hat, closed (0) to open (1). Closed hits automatically choke ringing open hats in Score."""
    n, rng, k = _n(0.11 + 0.78 * open), rng_for('hat', round(open, 2), variant), _hard(vel)
    d = 60 / (1 + 9 * open)
    out = 0.92 * _plate(n, rng, 3200, 14500, 36, d, 0.08)
    return _ends(out + banded(n, rng, [(6000, 16500, 0.32, d * 1.05), (3000, 7000, 0.11 * k, d * 1.9)], 0.0004), 0.02)


@voice('drum')
def ride(dur=1.6, bell=0.25, vel=0.8, variant=0):
    """Ride cymbal; `bell` adds the clear ping of the cup."""
    n, rng, k = _n(dur), rng_for('ride', variant), _hard(vel)
    out = 0.56 * _plate(n, rng, 500, 9500, 52, 3.2, 0.18)
    out += modal(n, [(r, bell * a * k, 3.0 + i) for i, (r, a) in enumerate(((1130, 1), (2210, .8), (3420, .6), (5150, .4)))],
                 rng, 0.2, 0.0004)
    return _ends(out + banded(n, rng, [(5200, 14000, 0.18 * k, 8.5), (4000, 12500, 0.36 * k, 155)], 0.0003), 0.2)


@voice('drum')
def clap(vel=0.8, variant=0):
    """Several hands at once."""
    n, rng = _n(0.35), rng_for('clap', variant)
    out = np.zeros((2, n))
    for late in np.cumsum(np.concatenate([[0], rng.uniform(0.006, 0.014, 4)])):
        i = int(late * SR)
        out[:, i:] += banded(n - i, rng, [(900, 3200, 0.5, 130), (2500, 8000, 0.18, 190)], 0.0004)
    return _ends(out + banded(n, rng, [(900, 4500, 0.16, 18)]), 0.05)


@voice('drum')
def snap(vel=0.8, variant=0):
    """Finger snap."""
    n, rng = _n(0.2), rng_for('snap', variant)
    out = modal(n, [(1650, .6, 75), (2450, .8, 95), (3900, .4, 130)], rng, 0.3, 0.0004)
    return _ends(out + banded(n, rng, [(1500, 7000, 0.35, 90)], 0.0003), 0.04)


# ------------------------------------------------------------------------- orchestral and world percussion

@voice('drum')
def tom(f=95.0, dur=0.7, vel=0.8, variant=0):
    """Kit tom at any pitch (80 floor .. 180 high)."""
    n, rng, k = _n(dur), rng_for('tom', round(f, 1), variant), _hard(vel)
    x = saturate(skin(n, f, rng, drop=0.7, fall=0.03, decay=6.5), 1.3)
    return _ends(_both(x) + banded(n, rng, [(200, 1200, .16, 50), (1500, 5500, .22 * k ** 2, 130)], 0.0005), 0.08)


@voice('drum')
def taiko(f=64.0, dur=1.7, vel=0.8, variant=0):
    """Huge barrel drum: armies, giants, raid bosses."""
    n, rng, k = _n(dur), rng_for('taiko', round(f, 1), variant), _hard(vel)
    x = tube_saturate(skin(n, f, rng, drop=0.95, fall=0.035, decay=3.2,
                           tones=((1, 1), (1.5, .58), (1.98, .36), (2.7, .22)), spread=0.78), drive=1.55, asym=0.12, sag=0.05)
    return _ends(_both(x) + banded(n, rng, [(85, 500, .32, 20), (500, 2300, .26 * k, 58), (2200, 7500, .14 * k ** 2, 125)],
                                   0.0006), 0.2)


@voice('drum')
def timpani(f=73.42, dur=2.2, vel=0.8, variant=0, roll=0.0):
    """Kettledrum, tuned: pass a note between D2 and A3. `roll` = seconds of roll with a crescendo."""
    n, rng, k = _n(dur + roll), rng_for('timpani', round(f, 1), variant, roll), _hard(vel)

    def hit(m, level):
        x = skin(m, f, rng, drop=0.05, fall=0.05, decay=1.7, spread=0.35, attack=0.002,
                 tones=((1, 1), (1.504, .62), (1.998, .40), (2.49, .22), (0.86, .25)))
        return x + banded(m, rng, [(70, 400, .20, 24), (400, 2200, .10 * k * level, 60)], 0.002, False)[0]
    if not roll:
        return _ends(hit(n, 1.0), 0.3)
    out, at = np.zeros(n), 0.0
    while at < roll:
        level = 0.25 + 0.75 * (at / roll) ** 1.6
        i = int(at * SR)
        out[i:] += 0.42 * level * hit(n - i, level)
        at += rng.uniform(0.055, 0.072)
    return _ends(out, 0.3)


@voice('drum')
def frame_drum(f=88.0, dur=0.8, stroke='dum', vel=0.8, variant=0):
    """Hand-held skin drum. `stroke`: 'dum' (centre) or 'tek' (edge). Old roads, ritual, travel."""
    n, rng, k = _n(dur if stroke == 'dum' else 0.35), rng_for('frame', stroke, round(f, 1), variant), _hard(vel)
    if stroke == 'dum':
        x = _both(skin(n, f, rng, drop=0.35, fall=0.025, decay=6.0, tones=((1, 1), (1.59, .35), (2.3, .15))))
        return _ends(x + banded(n, rng, [(100, 600, .20, 38), (900, 3500, .06 * k, 90)]), 0.1)
    x = _both(skin(n, f * 3.4, rng, drop=0.1, decay=26, tones=((1, .5), (1.6, .5), (2.3, .4))))
    return _ends(x + banded(n, rng, [(1500, 6500, .35 * k, 70)], 0.0004), 0.05)


@voice('drum')
def hand_drum(f=210.0, stroke='tone', dur=0.45, vel=0.8, variant=0):
    """Conga or goblet drum. `stroke`: 'bass', 'tone' or 'slap'. Jungle, desert, markets."""
    n, rng, k = _n(dur), rng_for('hand', stroke, round(f, 1), variant), _hard(vel)
    if stroke == 'bass':
        x = _both(skin(n, f * 0.42, rng, drop=0.5, fall=0.02, decay=9)) + banded(n, rng, [(150, 900, .12, 60)])
    elif stroke == 'slap':
        x = _both(skin(n, f * 1.5, rng, drop=0.2, decay=34, tones=((1, .5), (1.59, .6), (2.3, .5), (3.2, .4))))
        x += banded(n, rng, [(1200, 6500, .50 * k, 65)], 0.0003)
    else:
        x = _both(skin(n, f, rng, drop=0.15, decay=11, tones=((1, 1), (1.59, .3), (2.14, .15))))
        x += banded(n, rng, [(600, 3200, .12 * k, 80)], 0.0006)
    return _ends(x, 0.06)


@voice('drum')
def tambourine(dur=0.35, vel=0.8, variant=0):
    """Jingles: dances, festivals, forward motion."""
    n, rng = _n(dur), rng_for('tambourine', variant)
    out = np.zeros((2, n))
    for late in np.concatenate([[0], np.sort(rng.exponential(0.018, 5))]):
        i = min(n - 200, int(late * SR))
        out[:, i:] += _plate(n - i, rng, 4500, 13500, 14, 24, 0.0) * np.exp(-late * 14)
    return _ends(out + banded(n, rng, [(5000, 14000, .12, 26)], 0.0005), 0.05)


@voice('drum')
def sleigh_bells(dur=0.5, vel=0.8, variant=0):
    """A shake of small bells: snow, sleds, winter markets."""
    n, rng = _n(dur), rng_for('sleigh', variant)
    out = np.zeros((2, n))
    for _ in range(9):
        i = int(min(rng.exponential(0.035), dur * 0.5) * SR)
        f = rng.uniform(3300, 6200)
        out[:, i:] += modal(n - i, [(f, 1, 13), (f * 1.51, .6, 18), (f * 2.3, .3, 26)], rng, 0.9, 0.001) * 0.3
    return _ends(out + banded(n, rng, [(6000, 15000, .05, 16)], 0.003), 0.1)


@voice('drum')
def triangle(dur=1.8, vel=0.8, variant=0, muted=False):
    """Triangle, ringing or `muted`."""
    n, rng = _n(0.25 if muted else dur), rng_for('triangle', variant)
    d = 26 if muted else 2.4
    return _ends(modal(n, [(1520, .25, d), (3370, .7, d), (4690, 1, d * 1.2), (6540, .7, d * 1.4), (8630, .5, d * 1.7),
                           (11200, .3, d * 2.4)], rng, 0.3, 0.0006), 0.06)


@voice('drum')
def woodblock(f=820.0, vel=0.8, variant=0):
    """Hollow wood: clocks, puzzles, comedy."""
    n, rng = _n(0.22), rng_for('wood', round(f), variant)
    return _ends(modal(n, [(f, 1, 42), (f * 1.52, .5, 60), (f * 2.61, .3, 85)], rng, 0.15, 0.0005)
                 + banded(n, rng, [(800, 4000, .12, 150)], 0.0003), 0.03)


@voice('drum')
def claves(vel=0.8, variant=0):
    """Two hard sticks: sharp and high."""
    n, rng = _n(0.18), rng_for('claves', variant)
    return _ends(modal(n, [(2480, 1, 42), (5100, .25, 90)], rng, 0.15, 0.0004), 0.03)


@voice('drum')
def anvil(f=620.0, dur=1.2, vel=0.8, variant=0):
    """Struck iron: forges, prisons, war machines."""
    n, rng, k = _n(dur), rng_for('anvil', round(f), variant), _hard(vel)
    modes = [(f * r, a * k ** (i * 0.3), d) for i, (r, a, d) in enumerate((
        (1, .5, 5), (2.31, 1, 4.5), (3.62, .8, 6), (4.93, .65, 7), (6.71, .5, 9), (8.9, .4, 13), (12.3, .25, 20)))]
    return _ends(modal(n, modes, rng, 0.4, 0.0003) + banded(n, rng, [(2500, 12000, .5 * k, 150)], 0.0002), 0.15)


@voice('drum')
def gong(f=70.0, dur=7.0, vel=0.8, variant=0):
    """Tam-tam. The shimmer blooms after the strike. Rituals, reveals, defeat."""
    n, rng, k = _n(dur), rng_for('gong', round(f), variant), _hard(vel)
    t = np.arange(n) / SR
    bloom = 1 - 0.85 * np.exp(-t / 0.5)
    out = modal(n, [(f, 1, .5), (f * 1.52, .6, .6), (f * 2.07, .6, .7), (f * 2.74, .4, .8), (f * 3.4, .35, .9)], rng, 0.4, 0.006)
    out += 2.6 * _plate(n, rng, f * 4, 5200, 90, 0.9, 0.35) * bloom * k
    return _ends(out + banded(n, rng, [(1500, 7000, .10 * k, 1.3)], 0.2), 1.0)


# ----------------------------------------------------------------------------- drama: transitions and dread

@voice('fx', ref_dur=2.0)
def cymbal_swell(dur=2.5, vel=0.8, variant=0):
    """Soft mallets growing into the next bar. The peak falls exactly at `dur`; a tail follows it."""
    n, rng = _n(dur + 1.6), rng_for('swell', variant)
    t = np.arange(n) / SR
    env = np.where(t < dur, np.clip(t / dur, 0, 1) ** 2.4, np.exp(-(t - dur) * 2.6))
    low = banded(n, rng, [(400, 3000, .5, 0)], 0.001)
    high = banded(n, rng, [(3000, 14000, .5, 0)], 0.001) * np.where(t < dur, np.clip(t / dur, 0, 1), np.exp(-(t - dur) * 2))
    return _ends((low + high + 2.0 * _plate(n, rng, 400, 9000, 50, 0.05, 0.2)) * env, 0.4)


@voice('fx')
def reverse_cymbal(dur=1.6, vel=0.8, variant=0):
    """A crash backwards: sucked into the downbeat that comes at `dur`."""
    x = cymbal.__wrapped__(dur, variant=variant + 90)[:, ::-1]
    n = x.shape[1]
    return _ends(x * np.clip(np.arange(n) / (0.2 * n), 0, 1), 0.008)


@voice('fx')
def riser(dur=2.0, low=300.0, high=7000.0, vel=0.8, variant=0, tone=0.4):
    """Noise and pitch climbing together: a door is about to open."""
    n, rng = _n(dur), rng_for('riser', variant)
    t = np.arange(n) / SR
    u = t / dur
    out = np.stack([sweep(rng.standard_normal(n), (low, high * 0.5), (low * 3, min(high * 2, 16000))) for _ in range(2)])
    f = low * 0.5 * 2 ** (2.0 * ctl(n) / dur)
    saw = table(low * 2, lambda h, fh: 1 / h, 9000, cache_key='riser_saw')
    out += tone * np.stack([read((saw,), phase(f * c, n)) for c in (0.997, 1.004)])
    return _ends(out * u ** 1.7, 0.01)


@voice('fx')
def sub_drop(dur=1.8, f=90.0, vel=0.8, variant=0):
    """A sine falling through the floor, under a big hit."""
    n = _n(dur)
    t = np.arange(n) / SR
    ph = 2 * np.pi * np.cumsum(f * 0.30 + f * 0.70 * np.exp(-t / (dur * 0.28))) / SR
    return _ends((np.sin(ph) + 0.15 * np.sin(2 * ph)) * np.clip(t / 0.006, 0, 1) * np.exp(-t / (dur * 0.45)), dur * 0.3)


@voice('fx')
def boom(dur=3.0, f=46.0, vel=0.8, variant=0):
    """Cinematic impact: drum, sub and falling debris in one."""
    n, rng, k = _n(dur), rng_for('boom', variant), _hard(vel)
    x = saturate(skin(n, f, rng, drop=2.2, fall=0.05, decay=2.2, tones=((1, 1), (1.5, .4), (2.2, .25))), 2.0)
    return _ends(_both(x) + banded(n, rng, [(60, 300, .5, 5), (300, 1500, .30 * k, 9), (1500, 7000, .16 * k, 16),
                                            (900, 6000, .5 * k ** 2, 90)], 0.0006), 0.6)


@voice('fx', ref_dur=2.8)
def cinematic_drop(dur=3.4, f=72.0, vel=0.8, variant=0):
    """Colossal boss-phase impact: sub-bass dive + war drum punch + shimmering bronze wash."""
    n, rng, k = _n(dur), rng_for('cdrop', variant), _hard(vel)
    t = np.arange(n) / SR
    ph = 2 * np.pi * np.cumsum(f * 0.38 + f * 0.62 * np.exp(-t / (dur * 0.24))) / SR
    sub_s = (np.sin(ph) + 0.20 * np.sin(2 * ph)) * np.clip(t / 0.005, 0, 1) * np.exp(-t / (dur * 0.42))
    hit = saturate(skin(n, f * 0.72, rng, drop=2.0, fall=0.04, decay=2.5, tones=((1, 1), (1.5, .45), (2.1, .2))), 1.9)
    wash = 0.75 * _plate(n, rng, 280, 6500, 48, 1.35, 0.30) * (1.0 - 0.6 * np.exp(-t / 0.2))
    out = _both(0.70 * sub_s + 0.65 * hit) + wash * k + banded(n, rng, [(80, 400, .45, 6), (900, 7500, .38 * k, 75)], 0.0005)
    return _ends(out, 0.65)


@voice('fx', ref_dur=2.0)
def braam(f=36.71, dur=2.5, vel=0.8, variant=0, bright=0.7):
    """A wall of low brass that opens and closes: dread at the scale of buildings."""
    n, rng = _n(dur + 0.8), rng_for('braam', round(f, 1), variant)
    tc = ctl(n)
    env = ramp(tc, 0, 0.07) * (1 - ramp(tc, dur * 0.35, dur * 0.65 + 0.8)) ** 1.3
    out = np.zeros((2, n))
    tabs_of = _brass_tables(480.0)
    for r, a in ((1, 1.0), (2, .8), (3, .35), (4, .3)):
        out += a * section(f * r, n, rng, tabs_of(f * r), env,
                           np.clip(bright * env ** 0.7 * (0.8 + 0.4 * vel), 0, 1), 4, 9.0, 0.02, (4, 0.001, .4), 0.9)
    return _ends(saturate(out * 0.5, 1.8), 0.1)


@voice('fx')
def heartbeat(dur=0.9, f=48.0, vel=0.8, variant=0):
    """Lub-dub. Stealth, low health, dread."""
    n, rng = _n(dur), rng_for('heart', variant)
    out = skin(n, f, rng, drop=0.7, fall=0.03, decay=17, tones=((1, 1), (1.7, .2)))
    i = int(0.24 * SR)
    if n > i + 200:
        out[i:] += 0.7 * skin(n - i, f * 1.18, rng, drop=0.7, fall=0.025, decay=21, tones=((1, 1), (1.7, .2)))
    return _ends(shape_with(out, lambda x: lp_gain(x, 380), cache_key='hb_lp'), 0.08)


@voice('fx')
def waterphone(f=330.0, dur=5.0, vel=0.8, variant=0):
    """Bowed metal rods over water: something wrong in an empty place."""
    n, rng = _n(dur), rng_for('waterphone', round(f), variant)
    tc = ctl(n)
    out = np.zeros((2, n))
    for r in (1, 1.27, 1.63, 2.18, 2.71, 3.39, 4.27):
        bend = 1 + 0.018 * wander(tc, 1.2, rng) + 0.004 * np.sin(2 * np.pi * rng.uniform(3, 6) * tc)
        late = rng.uniform(0, dur * 0.35)
        env = ramp(tc, late, 0.3) * np.exp(-np.maximum(tc - late, 0) * rng.uniform(.5, 1.1)) * (1 + 0.4 * wander(tc, 7, rng))
        x = np.sin(2 * np.pi * phase(f * r * bend, n)) * up(np.maximum(env, 0), n) / r ** 0.4
        a = rng.uniform(0.1, 0.9) * np.pi / 2
        out += np.stack([x * np.cos(a), x * np.sin(a)])
    return _ends(out, 0.8)


@voice('fx', ref_dur=2.0)
def cluster(f=587.33, dur=4.0, vel=0.8, variant=0, rise=0.0, notes=6, bright=0.55):
    """High strings a semitone apart, optionally sliding up by `rise` semitones: horror and vertigo."""
    n, rng = _n(dur + 0.5), rng_for('cluster', round(f), variant)
    tc, t = ctl(n), np.arange(n) / SR
    env = ahr(tc, dur * 0.45, dur, 0.5)
    out = np.zeros((2, n))
    for i in range(notes):
        g = f * 2 ** (i / 12)
        tabs = (table(g * 2, lambda h, fh: 1 / h / (1 + (fh / 1800) ** 2) ** .6, cache_key='cl_d'),
                table(g * 2, lambda h, fh: 1 / h / (1 + (fh / 5200) ** 2) ** .6, cache_key='cl_l'))
        bend = 2 ** (rise * np.clip(tc / dur, 0, 1) ** 1.5 / 12 + 14 * wander(tc, 5, rng) / 1200)
        shake = 0.45 + 0.55 * np.abs(np.sin(np.pi * (rng.uniform(9.5, 12.5) * t + rng.random())))
        x = read(tabs, phase(g * bend, n, rng.random()), up(np.clip(bright * env, 0, 1), n)) * shake
        a = (i + 0.5) / notes * np.pi / 2
        out += np.stack([x * np.cos(a), x * np.sin(a)])
    return _ends(out * up(env, n) / np.sqrt(notes), 0.05)


# Names for `Score.beat`: (voice, settings, level in dB beside the kick, place in the stereo picture).
KIT = {
    'kick': (kick, {}, 0, 0), 'snare': (snare, {}, -1, .04), 'brush': (brush, {}, -7, .1), 'clap': (clap, {}, -5, 0),
    'snap': (snap, {}, -8, .1), 'rim': (rim, {}, -9, .15), 'hat': (hat, {}, -13, .28), 'hat_open': (hat, {'open': .7}, -12, .28),
    'ride': (ride, {}, -12, -.32), 'crash': (cymbal, {}, -5, -.2), 'shaker': (shaker, {}, -14, .35),
    'tom_high': (tom, {'f': 165.0}, -2, .25), 'tom_mid': (tom, {'f': 125.0}, -2, -.05), 'tom_low': (tom, {'f': 88.0}, -1, -.3),
    'drum': (drum, {}, -2, 0), 'taiko': (taiko, {}, 0, 0), 'taiko_high': (taiko, {'f': 92.0, 'dur': 1.0}, -4, .3),
    'timpani': (timpani, {}, -3, -.15), 'dum': (frame_drum, {}, -3, -.05), 'tek': (frame_drum, {'stroke': 'tek', 'f': 180.0}, -9, .15),
    'conga': (hand_drum, {}, -7, .22), 'conga_low': (hand_drum, {'stroke': 'bass', 'f': 130.0}, -5, .18),
    'slap': (hand_drum, {'stroke': 'slap'}, -8, .25), 'tambourine': (tambourine, {}, -13, .3),
    'sleigh_bells': (sleigh_bells, {}, -14, -.25), 'triangle': (triangle, {}, -16, .4), 'woodblock': (woodblock, {}, -11, .3),
    'claves': (claves, {}, -12, -.3), 'anvil': (anvil, {}, -7, .1), 'gong': (gong, {}, -4, 0),
    'heartbeat': (heartbeat, {}, -2, 0),
}

# Percussion voices that choke earlier ringing events in the same choke group (e.g. closed hat cuts open hat).
CHOKE_GROUPS = {
    'hat': 'hihat',
    'hat_open': 'hihat',
}

__all__ = [k for k, v in list(globals().items()) if getattr(v, 'kind', None) in ('drum', 'fx')] + ['KIT', 'CHOKE_GROUPS']

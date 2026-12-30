"""Pitched instruments. Every one takes a note name or Hz, a length in seconds, `vel` and `variant`.

    strings('D4', 3.0, bright=0.4, vel=0.7)                      a section, in stereo
    cello.phrase([(0, 1.5, 'D3', .8), (1.5, .5, 'E3', .7)])      one bow stroke through several notes

`vel` (0..1, nominal 0.8) changes the tone as well as the level: harder is brighter. `variant` picks another
performance of the same note. `dur` is the written length for sustained voices (the release is added)
and the whole ringing time for plucked ones.
"""
from __future__ import annotations

import numpy as np

from .core import (banded, ctl, modal, phase, ramp, read, resonances, rng_for, section, shape_with, solo, table, up,
                   voice, wander)
from .dsp import SR, ahr, db, saturate


def _n(seconds: float) -> int:
    return max(64, int(round(SR * seconds)))


def _bright(bright: float, vel: float) -> float:
    return float(np.clip(bright + 0.6 * (vel - 0.8), 0.0, 1.1))


def _ends(x: np.ndarray, fade: float = 0.06) -> np.ndarray:
    """Cosine fade over the last moments so nothing stops dead."""
    n = x.shape[-1]
    k = min(n, int(fade * SR))
    x[..., n - k:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, k + 1) / k)
    return x


# ----------------------------------------------------------------------------------------- bowed strings

def _wood(scale: float):
    """Radiation of a violin-family body. `scale` 1 = violin, 0.7 viola, 0.45 cello, 0.3 bass."""
    def gain(f):
        x = np.maximum(f, 1.0) / scale
        g = 0.42 + resonances(x, [(275, 0.55, 90), (455, 0.75, 110), (560, 0.7, 120), (900, 0.4, 320),
                                  (1300, 0.35, 500), (2600, 0.75, 1900)])
        o = np.log2(x)
        g *= 1 + 0.16 * np.sin(19.3 * o + 1.0) + 0.11 * np.sin(31.7 * o + 2.2) + 0.07 * np.sin(53.1 * o)
        cut = 7000.0 * scale ** 0.35
        return g * (x / 150) ** 2 / (1 + (x / 150) ** 2) / (1 + (f / cut) ** 2) ** 0.9
    return gain


def _family(f: float) -> float:
    return float(np.clip((f / 440.0) ** 0.55, 0.28, 1.0))


def _bow(bright: float):
    cut = 1300.0 * 2 ** (2.8 * bright)

    def tone(cut_now):
        return lambda h, fh: 1 / h / (1 + (fh / cut_now) ** 2) ** 0.6
    return tone(cut * 0.55), tone(cut * 1.7)


@voice('sustain', 'C1', 'E7', ref_dur=1.5)
def strings(f, dur, bright=0.5, attack=0.35, release=0.9, vel=0.8, variant=0, players=7, vibrato=1.0,
            width=0.85):
    """A bowed section: pads, swells, sung melodies in unison. Attack 0.1 for motion, 0.9 for mist."""
    n, rng = _n(dur + release), rng_for('strings', round(f, 2), variant)
    tc = ctl(n)
    env = ahr(tc, attack, dur, release) ** 1.2
    dark, light = _bow(_bright(bright, vel))
    blend = np.clip(0.25 + 0.6 * env + 0.08 * wander(tc, 2.0, rng), 0, 1)
    out = section(f, n, rng, (table(f, dark), table(f, light)), env, blend, players, 6.0, min(0.05, attack * 0.4),
                  (5.7, 0.0085 * vibrato, 0.25), width)
    out += banded(n, rng, [(1800, 6500, 0.012 * (0.4 + _bright(bright, vel)), 0.0)]) * up(env, n)
    return _ends(shape_with(out, _wood(_family(f))), 0.02)


@voice('sustain', 'C1', 'E7', ref_dur=1.5)
def tremolo(f, dur, bright=0.45, attack=0.15, release=0.25, vel=0.8, variant=0, rate=11.0, players=7, width=0.95):
    """Shivering repeated bows: suspense, cold, danger just out of sight."""
    n, rng = _n(dur + release), rng_for('tremolo', round(f, 2), variant)
    tc, t = ctl(n), np.arange(n) / SR
    env = ahr(tc, attack, dur, release)
    dark, light = _bow(_bright(bright, vel))
    tabs = (table(f, dark), table(f, light))
    out = np.zeros((2, n))
    for seat in np.linspace(-width, width, players):
        shake = 0.30 + 0.70 * np.abs(np.sin(np.pi * (rate * rng.uniform(0.88, 1.12) * t + rng.random()))) ** 0.7
        one = section(f, n, rng, tabs, env, 0.4 + 0.3 * env, 1, 7.0, 0.02, (5, 0.0, 0.2), 0)[0] * shake
        out[0] += one * np.cos((seat + 1) * np.pi / 4)
        out[1] += one * np.sin((seat + 1) * np.pi / 4)
    return _ends(shape_with(out * 1.9 / np.sqrt(players), _wood(_family(f))), 0.02)


@voice('sustain', 'C1', 'E7', ref_dur=0.15)
def spicc(f, dur, accent=1.0, vel=0.8, variant=0, bright=0.55, players=5, width=0.55):
    """Short off-the-string strokes: gallops, ostinatos, urgency. `dur` 0.08-0.25 s."""
    n, rng = _n(dur + 0.32), rng_for('spicc', round(f, 2), variant)
    tc = ctl(n)
    hold = max(0.03, dur * 0.55)
    env = ramp(tc, 0, 0.012) * np.where(tc < hold, 1.0, np.exp(-(tc - hold) / 0.055))
    blend = np.clip(1.05 * accent * np.exp(-tc / 0.10), 0, 1)
    dark, light = _bow(_bright(bright, vel * min(accent, 1.15)))
    out = section(f, n, rng, (table(f, dark), table(f, light)), env, blend, players, 5.0, 0.012, (5, 0, 1), width, 4.0)
    out += banded(n, rng, [(1200, 4200, 0.10, 45.0), (3500, 9000, 0.05, 80.0)], 0.003) * (0.5 + 0.6 * vel)
    return _ends(shape_with(out, _wood(_family(f))), 0.05) * (0.75 + 0.25 * accent)


@voice('pluck', 'C1', 'C7', ref_dur=0.8)
def pizz(f, dur=0.7, vel=0.8, variant=0, players=4):
    """Plucked section: mischief, tiptoe, light towns."""
    n, rng = _n(dur), rng_for('pizz', round(f, 2), variant)
    out = np.zeros((2, n))
    for _ in range(players):
        late, g = int(rng.uniform(0, 0.014) * SR), f * 2 ** (rng.normal(0, 4) / 1200)
        modes = [(g * h, np.sin(np.pi * h * 0.22) / h ** 1.1 * np.exp(-g * h / (1500 + 2600 * vel)),
                  5.0 + 3.6 * h + g / 180) for h in range(1, 16)]
        out[:, late:] += modal(n - late, modes, rng, 0.6)
    out += banded(n, rng, [(200, 1500, 0.10, 70)]) * vel
    return _ends(shape_with(out / 2, _wood(_family(f) * 1.1)), 0.05)


def _bowed_solo(name, scale, bright, attack, glide, noise):
    def tables(b):
        dark, light = _bow(b)
        return lambda f: (table(f, dark), table(f, light))

    def play(notes, variant=0, bright=bright, attack=attack, release=0.22, glide=glide, vibrato=1.0):
        rng = rng_for(name, notes, variant)
        sig, amp, _ = solo(notes, tables(bright), rng, attack=attack, release=release, glide=glide,
                           vib=(5.5, 0.0105 * vibrato, 0.22), scoop=0.006, dip=0.22, swell=0.35, bright=0.5)
        hair = banded(len(sig), rng, [(1500, 6000, noise, 0.0)], stereo=False)[0] * amp
        return _ends(shape_with(sig + hair, _wood(scale)), 0.03)
    return play


_violin = _bowed_solo('violin', 1.0, 0.62, 0.07, 0.07, 0.020)
_viola = _bowed_solo('viola', 0.72, 0.52, 0.08, 0.08, 0.020)
_cello = _bowed_solo('cello', 0.46, 0.55, 0.09, 0.09, 0.022)



def _single(play, f, dur, vel, variant, default, kw):
    kw.setdefault('bright', default)
    kw['bright'] = float(np.clip(kw['bright'] + 0.6 * (vel - 0.8), 0.0, 1.1))
    return play(((0.0, float(dur), float(f), 0.8),), variant=variant, **kw)


@voice('sustain', 'G3', 'A7', ref_dur=1.2, phrase=_violin)
def violin(f, dur, vel=0.8, variant=0, **kw):
    """Solo violin. Sweet above A4, throaty below."""
    return _single(_violin, f, dur, vel, variant, 0.62, kw)


@voice('sustain', 'C3', 'E6', ref_dur=1.2, phrase=_viola)
def viola(f, dur, vel=0.8, variant=0, **kw):
    """Solo viola: dusky, human, good for loneliness."""
    return _single(_viola, f, dur, vel, variant, 0.52, kw)


@voice('sustain', 'C2', 'A5', ref='D3', ref_dur=1.2, phrase=_cello)
def cello(f, dur, vel=0.8, variant=0, **kw):
    """Solo cello: grief, dignity, memory."""
    return _single(_cello, f, dur, vel, variant, 0.55, kw)


# --------------------------------------------------------------------------------------------- woodwinds

def _wind(name, dark, light, *, air, attack, glide, vib, scoop=0.010, formants=None, chiff=0.0, bright=0.45):
    def play(notes, variant=0, bright=bright, breath=1.0, attack=attack, release=0.13, glide=glide, vibrato=1.0):
        rng = rng_for(name, notes, variant)
        sig, amp, pitch = solo(notes, lambda f: (table(f, dark), table(f, light)), rng, attack=attack,
                               release=release, glide=glide, vib=(vib[0], vib[1] * vibrato, vib[2]), scoop=scoop,
                               dip=0.30, swell=0.25, bright=bright)
        f0 = float(np.median(pitch))
        sig = sig + banded(len(sig), rng, [(max(500.0, f0 * 1.4), 6500, air * breath, 0.0)], stereo=False)[0] * amp ** 0.7
        if chiff:
            for a, _, f, v in notes:
                i = int(a * SR)
                k = min(len(sig) - i, int(0.09 * SR))
                sig[i:i + k] += banded(k, rng, [(f * 1.6, f * 3.4, chiff * v * breath, 45.0)], 0.006, False)[0]
        return _ends(shape_with(sig, formants) if formants else sig, 0.03)
    return play


def _levels(*values):
    """Harmonic levels given one by one; everything above is silent."""
    v = np.array(values + (0.0,))
    return lambda h, fh: v[np.minimum(h.astype(int), len(v)) - 1]


_flute = _wind('flute', _levels(1, .16, .05, .012),
               lambda h, fh: 1 / h ** 1.25 * np.exp(-fh / 5200) * np.where(h == 2, 1.15, 1.0) * (h <= 14),
               air=0.040, attack=0.075, glide=0.05, vib=(5.0, 0.0055, 0.30), chiff=0.13, bright=0.32)
_pan = _wind('panflute', _levels(1, .06, .12, .02),
             lambda h, fh: np.where(h % 2 == 1, 1.0, 0.25) / h ** 1.5 * (h <= 10),
             air=0.13, attack=0.05, glide=0.07, vib=(4.8, 0.007, 0.35), scoop=0.022, chiff=0.35, bright=0.3)
_ocarina = _wind('ocarina', _levels(1, .02, .03), _levels(1, .07, .08, .02),
                 air=0.030, attack=0.045, glide=0.045, vib=(5.2, 0.0065, 0.25), scoop=0.014, chiff=0.10, bright=0.4)
_whistle = _wind('whistle', _levels(1, .30, .10, .05), lambda h, fh: 1 / h ** 1.1 * np.exp(-fh / 8000) * (h <= 12),
                 air=0.035, attack=0.03, glide=0.035, vib=(5.6, 0.006, 0.22), scoop=0.008, chiff=0.16, bright=0.45)
_clarinet = _wind('clarinet', lambda h, fh: np.where(h % 2 == 1, 1.0, 0.06) / h ** 1.6 * np.exp(-fh / 1700),
                  lambda h, fh: np.where(h % 2 == 1, 1.0, np.clip(fh / 2600, 0.08, 0.9)) / h * np.exp(-fh / 3000),
                  air=0.012, attack=0.055, glide=0.04, vib=(5.0, 0.0022, 0.4), scoop=0.004, bright=0.45)
_oboe = _wind('oboe', lambda h, fh: 1 / h ** 0.75 * np.exp(-fh / 2200),
              lambda h, fh: 1 / h ** 0.45 * np.exp(-fh / 3600),
              air=0.010, attack=0.04, glide=0.04, vib=(5.4, 0.0065, 0.25), scoop=0.005, bright=0.45,
              formants=lambda f: 0.30 + resonances(f, [(1050, 0.9, 500), (2800, 0.55, 900)]) * (f / (f + 180)))
_bassoon = _wind('bassoon', lambda h, fh: 1 / h ** 0.7 * np.exp(-fh / 900),
                 lambda h, fh: 1 / h ** 0.45 * np.exp(-fh / 1900),
                 air=0.010, attack=0.05, glide=0.05, vib=(5.0, 0.005, 0.3), scoop=0.005, bright=0.45,
                 formants=lambda f: 0.25 + resonances(f, [(480, 1.0, 260), (1150, 0.5, 500)]))


@voice('sustain', 'C4', 'C7', ref='A5', phrase=_flute)
def flute(f, dur, vel=0.8, variant=0, **kw):
    """Concert flute: air, distance, daybreak."""
    return _single(_flute, f, dur, vel, variant, 0.32, kw)


@voice('sustain', 'G3', 'G6', ref='D5', phrase=_pan)
def panflute(f, dur, vel=0.8, variant=0, **kw):
    """Breathy pipe: wind-worn places, old customs."""
    return _single(_pan, f, dur, vel, variant, 0.30, kw)


@voice('sustain', 'A4', 'F6', ref='D5', phrase=_ocarina)
def ocarina(f, dur, vel=0.8, variant=0, **kw):
    """Round clay whistle: childhood, small towns."""
    return _single(_ocarina, f, dur, vel, variant, 0.40, kw)


@voice('sustain', 'D5', 'D7', ref='D5', phrase=_whistle)
def whistle(f, dur, vel=0.8, variant=0, **kw):
    """Tin whistle or recorder: fields, travel, folk dances."""
    return _single(_whistle, f, dur, vel, variant, 0.45, kw)


@voice('sustain', 'D3', 'G6', ref='D4', phrase=_clarinet)
def clarinet(f, dur, vel=0.8, variant=0, **kw):
    """Hollow and warm: evening, wit, thought."""
    return _single(_clarinet, f, dur, vel, variant, 0.45, kw)


@voice('sustain', 'Bb3', 'G6', phrase=_oboe)
def oboe(f, dur, vel=0.8, variant=0, **kw):
    """Plaintive reed: longing, pastoral sadness."""
    return _single(_oboe, f, dur, vel, variant, 0.45, kw)


@voice('sustain', 'Bb1', 'D5', ref='D3', phrase=_bassoon)
def bassoon(f, dur, vel=0.8, variant=0, **kw):
    """Low reed: creatures, comedy, damp corridors."""
    return _single(_bassoon, f, dur, vel, variant, 0.45, kw)


# ------------------------------------------------------------------------------------------------- brass

def _brass(centre: float, steep: float = 2.6):
    """(soft, blazing) harmonic shapes. Brass turns bright as it gets loud; that is most of its sound."""
    def light(h, fh):
        return (0.25 + (fh / centre) / (1 + (fh / centre))) / (1 + (fh / (centre * 1.9)) ** steep)
    return (lambda h, fh: 1 / (1 + (fh / (centre * 0.55)) ** 2.6)), light


def _brass_solo(name, centre, attack, vib):
    dark, light = _brass(centre)

    def play(notes, variant=0, bright=0.6, attack=attack, release=0.12, glide=0.045, vibrato=1.0):
        rng = rng_for(name, notes, variant)
        sig, amp, _ = solo(notes, lambda f: (table(f, dark), table(f, light)), rng, attack=attack, release=release,
                           glide=glide, vib=(5.0, vib * vibrato, 0.40), scoop=0.012, dip=0.40, swell=0.30,
                           bright=bright)
        return sig + banded(len(sig), rng, [(900, 4000, 0.007, 0.0)], stereo=False)[0] * amp
    return play


_horn = _brass_solo('horn', 620.0, 0.055, 0.0030)
_trumpet = _brass_solo('trumpet', 1500.0, 0.030, 0.0055)


@voice('sustain', 'F2', 'F5', ref='A3', phrase=_horn)
def horn(f, dur, bright=0.6, vel=0.8, variant=0, **kw):
    """French horn: nobility, distance, a call across a valley."""
    return _single(_horn, f, dur, vel, variant, 0.6, dict(kw, bright=bright))


@voice('sustain', 'E3', 'C6', phrase=_trumpet)
def trumpet(f, dur, bright=0.6, vel=0.8, variant=0, **kw):
    """Trumpet: heraldry, triumph, alarm."""
    return _single(_trumpet, f, dur, vel, variant, 0.6, dict(kw, bright=bright))


def _brass_section(name, f, dur, centre, bright, attack, release, vel, variant, players, width):
    n, rng = _n(dur + release), rng_for(name, round(f, 2), variant)
    tc = ctl(n)
    env = ahr(tc, attack, dur, release) * (0.86 + 0.14 * np.exp(-tc / 0.25))
    dark, light = _brass(centre)
    b = _bright(bright, vel)
    blend = np.clip((b + 0.25 * np.exp(-tc / 0.12)) * ramp(tc, 0.01, attack * 2.2 + 0.03) * (0.4 + 0.6 * env), 0, 1)
    return _ends(section(f, n, rng, (table(f, dark), table(f, light)), env, blend, players, 5.0, 0.018,
                         (4.8, 0.0022, 0.4), width), 0.02)


@voice('sustain', 'F2', 'F5', ref='A3')
def horns(f, dur, bright=0.65, attack=0.06, release=0.25, vel=0.8, variant=0, players=4, width=0.6):
    """Four horns: heroic themes, wide chords."""
    return _brass_section('horns', f, dur, 640.0, bright, attack, release, vel, variant, players, width)


@voice('sustain', 'E1', 'Bb4', ref='D2')
def low_brass(f, dur, bright=0.6, attack=0.045, release=0.22, vel=0.8, variant=0, players=4, width=0.5):
    """Trombones and tuba: threat, weight, stabs under a boss."""
    return _brass_section('low_brass', f, dur, 560.0, bright, attack, release, vel, variant, players, width)


@voice('sustain', 'E3', 'C6')
def trumpets(f, dur, bright=0.6, attack=0.03, release=0.16, vel=0.8, variant=0, players=3, width=0.5):
    """Three trumpets: fanfares, stabs, victory."""
    return _brass_section('trumpets', f, dur, 1450.0, bright, attack, release, vel, variant, players, width)


# ----------------------------------------------------------------------------------- voices and organ

# Formants (Hz, dB, bandwidth) for u / o / a, by singer, after the classic published vowel tables.
_VOWELS = {
    'bass':    (((350, 0, 40), (600, -16, 80), (2400, -30, 100), (2675, -28, 120)),
                ((400, 0, 45), (750, -10, 80), (2400, -21, 100), (2600, -20, 120)),
                ((600, 0, 60), (1040, -6, 70), (2250, -10, 110), (2450, -10, 120))),
    'tenor':   (((350, 0, 45), (600, -16, 70), (2700, -20, 100), (2900, -17, 120)),
                ((400, 0, 50), (800, -9, 80), (2600, -14, 100), (2800, -14, 120)),
                ((650, 0, 80), (1080, -5, 90), (2650, -9, 120), (2900, -10, 130))),
    'alto':    (((325, 0, 50), (700, -10, 70), (2530, -28, 170), (3500, -38, 180)),
                ((450, 0, 70), (800, -8, 80), (2830, -18, 100), (3500, -28, 130)),
                ((800, 0, 80), (1150, -4, 90), (2800, -18, 120), (3500, -30, 130))),
    'soprano': (((325, 0, 60), (700, -14, 70), (2700, -30, 170), (3800, -38, 180)),
                ((450, 0, 70), (800, -10, 80), (2830, -20, 100), (3800, -22, 130)),
                ((800, 0, 80), (1150, -5, 90), (2900, -20, 120), (3900, -24, 130))),
}


def throat(f0: float, vowel: float):
    """Filter of a singer at pitch `f0`; vowel 0 'oo', 0.5 'oh', 1 'ah'."""
    who = 'bass' if f0 < 150 else 'tenor' if f0 < 262 else 'alto' if f0 < 440 else 'soprano'
    u, o, a = _VOWELS[who]
    v = float(np.clip(vowel, 0, 1)) * 2
    lo, hi, w = (u, o, v) if v < 1 else (o, a, v - 1)
    peaks = []
    for i, (p, q) in enumerate(zip(lo, hi)):
        c, d, b = (p[k] * (1 - w) + q[k] * w for k in range(3))
        if i == 0:
            c = max(c, f0 * 1.03)                    # singers open the first resonance to meet the note
        peaks.append((c, db(d) * (c / 500) ** 0.5, b * 2.2))
    return lambda f: 0.02 + resonances(f, peaks)


@voice('sustain', 'E2', 'C6', ref_dur=2.0)
def choir(f, dur, open_vowel=0.5, attack=0.6, release=1.0, vel=0.8, variant=0, players=9, width=0.9):
    """A choir in stereo, 'oo' (0) to 'ah' (1): awe, ritual, grief, doom."""
    n, rng = _n(dur + release), rng_for('choir', round(f, 2), variant)
    tc = ctl(n)
    env = ahr(tc, attack, dur, release) ** 1.15
    b = 1500 * 2 ** (1.4 * _bright(0.5 + 0.3 * open_vowel, vel))
    dark = table(f, lambda h, fh: 1 / h ** 0.8 / (1 + (fh / (b * 0.45)) ** 2) ** 0.6)
    light = table(f, lambda h, fh: 1 / h ** 0.55 / (1 + (fh / (b * 1.6)) ** 2) ** 0.6)
    out = section(f, n, rng, (dark, light), env, np.clip(0.15 + 0.7 * env, 0, 1), players, 9.0,
                  min(0.09, attack * 0.4), (5.2, 0.0075, 0.35), width, 5.0)
    out += banded(n, rng, [(400, 5000, 0.05, 0.0)]) * up(env, n)
    return _ends(shape_with(out, throat(f, open_vowel)), 0.02)


def _singer(notes, variant=0, vowel=0.8, attack=0.09, release=0.25, glide=0.09, vibrato=1.0, bright=0.5):
    rng = rng_for('soprano', notes, variant)
    sig, amp, pitch = solo(notes, lambda f: (table(f, lambda h, fh: 1 / h ** 0.9 / (1 + (fh / 1400) ** 2)),
                                             table(f, lambda h, fh: 1 / h ** 0.5 / (1 + (fh / 4200) ** 2))),
                           rng, attack=attack, release=release, glide=glide, vib=(5.6, 0.013 * vibrato, 0.25),
                           scoop=0.012, dip=0.12, swell=0.40, bright=bright)
    sig = sig + banded(len(sig), rng, [(980, 6500, 0.022, 0.0)], stereo=False)[0] * amp
    return _ends(shape_with(sig, throat(float(np.median(pitch)), vowel)), 0.03)


@voice('sustain', 'A2', 'C6', ref='D5', ref_dur=1.5, phrase=_singer)
def singer(f, dur, vel=0.8, variant=0, **kw):
    """One wordless voice (soprano high, tenor low): lament, spirits, the human centre of a scene."""
    return _single(_singer, f, dur, vel, variant, 0.5, kw)


@voice('sustain', 'C1', 'C6', ref='D4')
def organ(f, dur, stops=(1.0, 0.7, 0.45, 0.3, 0.22), attack=0.04, release=0.28, vel=0.8, variant=0, reed=0.25,
          tremulant=0.0):
    """Pipe organ. `stops` = levels of the 8', 4', 2 2/3', 2' and mixture ranks; `reed` adds snarl."""
    n, rng = _n(dur + release), rng_for('organ', round(f, 2), variant)
    tc = ctl(n)
    env = ahr(tc, attack, dur, release)
    out = np.zeros((2, n))
    ranks = [(1, stops[0]), (2, stops[1]), (3, stops[2]), (4, stops[3])]
    ranks += [(r, stops[4] * 0.55) for r in (6, 8, 12)] if len(stops) > 4 else []
    if f > 110:
        ranks.append((0.5, 0.35 * stops[0]))
    for r, a in ranks:
        if not a or f * r > 9000:
            continue
        pipe = table(f * r, lambda h, fh: 1 / h ** 2.1 * np.exp(-fh / 6000))
        out += a * section(f * r, n, rng, (pipe,), env, None, 2, 1.8, 0.012, (6, 0.0025 * tremulant, 0.1), 0.8, 0.8)
    if reed:
        reeds = table(f, lambda h, fh: 1 / h ** 0.6 * np.exp(-fh / 2600))
        out += reed * section(f, n, rng, (reeds,), env, None, 2, 2.5, 0.012, (6, 0, 0.1), 0.5, 0.8)
    return _ends(out + banded(n, rng, [(f * 2, f * 6 + 800, 0.10, 40.0)], 0.004), 0.02)


# ------------------------------------------------------------------------------- piano and plucked strings

@voice('pluck', 'A0', 'C8', ref_dur=2.0)
def piano(f, dur=2.4, bright=0.55, vel=0.8, variant=0, felt=0.0):
    """Concert piano. `felt` 1 = soft upright with the practice pedal down: close, sleepy, private."""
    n, rng = _n(dur), rng_for('piano', round(f, 2), variant)
    m = 69 + 12 * np.log2(f / 440)
    stiff = max(1.2e-4, 2.5e-4 * np.exp(0.055 * (m - 57)))
    b = np.clip(_bright(bright, vel) * (1 - 0.45 * felt), 0.05, 1.1)
    cut = (750 + 3600 * b ** 1.4) * (f / 262) ** 0.25
    base = 0.55 * (f / 262) ** 0.75 * (1 + 0.6 * felt)
    modes = []
    for h in range(1, 34):
        fh = f * h * np.sqrt(1 + stiff * h * h)
        a = (0.25 + abs(np.sin(np.pi * h * 0.123))) / h ** 0.55 * np.exp(-fh / cut) * (fh / (fh + 70))
        if fh > 15000 or a < 2e-4:
            break
        d = base * (1 + 0.20 * h + 0.012 * h * h)
        c = 2 ** (rng.normal(0, 0.45) / 1200)
        # Two strings a hair apart: a quick bright strike and a slow after-ring that beats against it.
        modes += [(fh * c, a * 0.78, 2.3 * d), (fh / c * 1.00015, a * 0.34, 0.55 * d)]
    out = modal(n, modes, rng, 0.55, 0.0012 + 0.004 * felt)
    knock = banded(n, rng, [(60, 260, 0.05 + 0.05 * felt, 38), (900, 3800, 0.035 * b, 130)], 0.0008)
    lean = np.clip((m - 60) / 60, -0.4, 0.4)                     # low strings sit left, high ones right
    return _ends((out + knock * (0.4 + 0.6 * vel)) * [[1 - lean], [1 + lean]], min(0.14, dur * 0.3))


def plucked(name, f, dur, vel, variant, *, pick, slope, cut, damp, stiff=5e-5, body=None, noise=0.06,
            noise_band=(900, 4500), pair=0.8, width=0.35, attack=0.0015):
    """Any plucked string. `pick` = where it is plucked (0..0.5), `slope` = how fast harmonics fall,
    `cut` = brightness in Hz, `damp` = decay per second as (base, per harmonic, per kHz)."""
    n, rng = _n(dur), rng_for(name, round(f, 2), variant)
    pick = pick * rng.uniform(0.94, 1.06)
    cut = cut * (0.35 + 0.8 * vel)
    modes = []
    for h in range(1, 40):
        fh = f * h * np.sqrt(1 + stiff * h * h)
        if fh > 14000:
            break
        a = abs(np.sin(np.pi * h * pick)) / h ** slope * np.exp(-fh / cut)
        d = damp[0] + damp[1] * h + damp[2] * fh / 1000
        c = 2 ** (rng.normal(0, pair) / 1200)
        modes += [(fh * c, a * 0.6, d), (fh / c, a * 0.4, d * 0.8)]
    out = modal(n, modes, rng, width, attack)
    out += banded(n, rng, [(*noise_band, noise * vel, 110)], 0.0006)
    if body:
        out = shape_with(out, body)
    return _ends(out, min(0.09, dur * 0.3))


@voice('pluck', 'C1', 'G7', ref_dur=1.5)
def harp(f, dur=2.6, vel=0.8, variant=0):
    """Concert harp: water, dream, light, a page turning."""
    return plucked('harp', f, dur, vel, variant, pick=0.36, slope=1.05, cut=5600, damp=(0.7, 0.32, 0.9),
                   body=lambda x: 0.75 + resonances(x, [(210, 0.45, 160), (420, 0.35, 260), (1500, 0.25, 1500)]),
                   noise=0.022, noise_band=(500, 2600), attack=0.0025, width=0.45)


@voice('pluck', 'E2', 'B5', ref='D4', ref_dur=1.2)
def guitar(f, dur=1.8, vel=0.8, variant=0, steel=0.0):
    """Acoustic guitar, nylon (0) to steel (1): campfires, roads, safe rooms."""
    return plucked('guitar', f, dur, vel, variant, pick=0.19 - 0.06 * steel, slope=0.95 - 0.2 * steel,
                   cut=3300 + 3600 * steel, damp=(1.3 - 0.4 * steel, 0.40, 1.1 - 0.4 * steel), stiff=6e-5,
                   body=lambda x: 0.55 + resonances(x, [(105, 1.0, 40), (205, 0.9, 60), (390, 0.45, 160),
                                                        (2400, 0.35, 2200)]),
                   noise=0.05 + 0.03 * steel, noise_band=(1200, 5500))


@voice('pluck', 'F1', 'F6', ref='D4', ref_dur=1.0)
def harpsichord(f, dur=1.6, vel=0.8, variant=0):
    """Two ranks of quills: courts, clockwork, aristocratic menace."""
    a = plucked('harpsichord', f, dur, 0.85, variant, pick=0.10, slope=0.45, cut=7500, damp=(1.3, 0.12, 0.45),
                noise=0.08, noise_band=(2500, 9000))
    b = plucked('harpsichord4', f * 2, dur, 0.85, variant, pick=0.09, slope=0.5, cut=8500, damp=(1.6, 0.16, 0.45),
                noise=0.03)
    return shape_with(a + 0.42 * b, lambda x: 0.6 + resonances(x, [(260, 0.4, 200), (900, 0.5, 900),
                                                                   (3000, 0.5, 2600)]))


@voice('pluck', 'D2', 'D7', ref='D4', ref_dur=1.2)
def koto(f, dur=1.8, vel=0.8, variant=0):
    """Bright zither or lute with a firm pick: deserts, gardens, old stories."""
    return plucked('koto', f, dur, vel, variant, pick=0.12, slope=0.7, cut=4300, damp=(1.2, 0.35, 0.8), stiff=9e-5,
                   body=lambda x: 0.6 + resonances(x, [(300, 0.5, 160), (750, 0.4, 300)]),
                   noise=0.09, noise_band=(1800, 6500))


@voice('pluck', 'E1', 'G3', ref='D2', ref_dur=0.8)
def bass_pluck(f, dur=1.4, vel=0.8, variant=0):
    """Upright bass, plucked: grounds towns, jazz, sneaking."""
    return plucked('bass', f, dur, vel, variant, pick=0.30, slope=0.85, cut=1900, damp=(1.4, 0.55, 2.0),
                   body=lambda x: 0.8 + resonances(x, [(98, 0.5, 60), (190, 0.4, 90), (700, 0.35, 700)]),
                   noise=0.06, noise_band=(300, 1800), width=0.05, attack=0.004)


# -------------------------------------------------------------------------------------- bars, bells, glass

def struck(name, f, dur, vel, variant, partials, *, pair=1.2, hit=None, width=0.35, attack=0.001):
    """Any struck object. `partials` = [(ratio to f, level, decay per second), ...]; `hit` = noise bands."""
    n, rng = _n(dur), rng_for(name, round(f, 2), variant)
    soft = 0.35 + 0.8 * vel
    modes = []
    for i, (r, a, d) in enumerate(partials):
        a = a * soft ** min(i, 3) * rng.uniform(0.88, 1.12) if i else a
        c = 2 ** (rng.normal(0, pair) / 1200)
        modes += [(f * r * c, a * 0.6, d), (f * r / c, a * 0.4, d * 0.9)]
    out = modal(n, modes, rng, width, attack)
    if hit:
        out += banded(n, rng, hit, 0.0005) * vel
    return _ends(out, min(0.12, dur * 0.3))


@voice('pluck', 'C4', 'C8', ref='A5', ref_dur=1.5)
def celesta(f, dur=2.2, vel=0.8, variant=0):
    """Snow, crystals, wonder, a secret found."""
    return struck('celesta', f, dur, vel, variant, [(1, 1, 1.5), (2.003, .16, 2.4), (4.0, .30, 5.5), (10.1, .07, 22)],
                  hit=[(700, 3000, 0.03, 130)])


@voice('pluck', 'G4', 'C8', ref='A5', ref_dur=1.5)
def glockenspiel(f, dur=2.4, vel=0.8, variant=0):
    """Harder and brighter than the celesta: magic, reward, frost edges."""
    return struck('glock', f, dur, vel, variant, [(1, 1, 1.6), (2.756, .42, 4.0), (5.404, .22, 9), (8.93, .10, 18)],
                  hit=[(3000, 9000, 0.05, 160)])


@voice('pluck', 'C4', 'C7', ref='A5', ref_dur=1.2)
def music_box(f, dur=1.8, vel=0.8, variant=0):
    """Innocence, memory, and both of them gone wrong."""
    return struck('box', f, dur, vel, variant, [(1, 1, 2.6), (2.0, .10, 4), (6.27, .24, 11), (12.4, .05, 26)],
                  pair=2.4, hit=[(2500, 8000, 0.05, 240)])


@voice('pluck', 'B3', 'E6', ref='B4', ref_dur=1.0)
def kalimba(f, dur=1.4, vel=0.8, variant=0):
    """Thumb piano: warm, small, playful, rainy afternoons."""
    return struck('kalimba', f, dur, vel, variant, [(1, 1, 3.0), (2.0, .08, 5), (5.4, .16, 22), (6.3, .09, 26)],
                  pair=1.6, hit=[(250, 1200, 0.12, 60), (2000, 5000, 0.03, 160)])


@voice('pluck', 'C2', 'C7', ref='D4', ref_dur=0.8)
def marimba(f, dur=1.1, vel=0.8, variant=0):
    """Wooden bars: jungle, puzzle, light movement."""
    k = (f / 262) ** 0.6
    return struck('marimba', f, dur, vel, variant, [(1, 1, 4.2 * k), (3.98, .22, 13 * k), (9.9, .07, 30)],
                  hit=[(200, 1400, 0.10, 75)])


@voice('pluck', 'F3', 'F6', ref_dur=1.5)
def vibraphone(f, dur=2.8, vel=0.8, variant=0, motor=4.6):
    """Metal bars with a slow motor: night, lounge, underwater calm."""
    x = struck('vibes', f, dur, vel, variant, [(1, 1, 0.9), (3.99, .16, 2.8), (9.8, .05, 10)],
               hit=[(400, 2500, 0.03, 90)])
    t = 2 * np.pi * motor * np.arange(x.shape[-1]) / SR
    return x * (1 + 0.28 * np.stack([np.sin(t), np.sin(t + 1.2)]))


@voice('pluck', 'C3', 'A5', ref='D4', ref_dur=1.5)
def handpan(f, dur=2.6, vel=0.8, variant=0):
    """Steel tongue or handpan: meditation, dusk, floating."""
    return struck('handpan', f, dur, vel, variant, [(1, 1, 1.7), (2.0, .55, 2.2), (3.0, .28, 3.0), (4.07, .07, 7),
                                                    (5.2, .05, 10)], pair=2.0, hit=[(180, 900, 0.10, 55)], attack=0.003)


@voice('pluck', 'C3', 'C6', ref='D4', ref_dur=2.0)
def chimes(f, dur=4.5, vel=0.8, variant=0):
    """Tubular bells: hours, omens, ceremony."""
    return struck('chimes', f, dur, vel, variant, [(1.0, 1, .9), (.605, .22, .7), (1.495, .75, 1.2), (2.085, .55, 1.8),
                                                   (2.78, .35, 2.8), (3.565, .18, 4.5), (4.4, .1, 6)], pair=1.0,
                  hit=[(1500, 6000, 0.06, 90)], width=0.5)


@voice('pluck', 'G1', 'C5', ref='D3', ref_dur=2.0)
def bell(f, dur=6.0, vel=0.8, variant=0):
    """A cast church bell with its minor third: cathedrals, death, warning."""
    return struck('bell', f, dur, vel, variant, [(1, .8, .55), (.5, .55, .32), (1.19, .55, .75), (1.5, .28, 1.0),
                                                 (2.0, 1, 1.1), (2.51, .30, 2.0), (2.66, .28, 2.2), (3.01, .40, 2.6),
                                                 (4.1, .30, 4.0), (5.4, .20, 6.5), (6.8, .10, 9)], pair=1.6,
                  hit=[(800, 5000, 0.10, 60)], width=0.55)


@voice('sustain', 'C3', 'C6', ref_dur=2.0)
def glass(f, dur, attack=0.35, release=0.9, vel=0.8, variant=0):
    """Rubbed glass: ghosts, ice, held breath."""
    n, rng = _n(dur + release), rng_for('glass', round(f, 2), variant)
    tc = ctl(n)
    env = ahr(tc, attack, dur, release)
    out = section(f, n, rng, (table(f, _levels(1, .10, .16, .03, .04)),), env * (1 + 0.10 * np.sin(27 * tc)), None, 3,
                  2.5, 0.06, (4.4, 0.0018, 0.2), 0.7, 3.0)
    return _ends(out + banded(n, rng, [(min(f * 2.5, 6000), 7500, 0.010, 0.0)]) * up(env, n), 0.02)


# ------------------------------------------------------------------------------------ electric and synthetic

@voice('pluck', 'E1', 'E7', ref='D4', ref_dur=1.5)
def epiano(f, dur=2.0, vel=0.8, variant=0, tremolo=0.25):
    """Tine electric piano: late night, rain on glass, lo-fi rest."""
    k = 0.8 + 0.35 * np.log2(f / 130 + 1)
    hard = 0.25 + vel
    x = struck('epiano', f, dur, vel, variant, [(1, 1, .9 * k), (2, .30 * hard, 1.6 * k), (3, .13 * hard, 2.4 * k),
                                                (4, .05 * hard, 3.2 * k), (7.1, .10, 9.0), (13.6, .03, 22)],
               pair=0.5, hit=[(150, 700, 0.05, 60)], attack=0.0018)
    s = np.sin(2 * np.pi * 4.8 * np.arange(x.shape[-1]) / SR)
    return x * (1 + tremolo * np.stack([s, -s]))


@voice('sustain', 'C1', 'C7', ref_dur=2.0)
def pad(f, dur, bright=0.35, attack=0.9, release=1.4, vel=0.8, variant=0, motion=0.35, players=7, width=1.0):
    """Warm analogue pad whose colour drifts by itself: space, calm, night, menus."""
    n, rng = _n(dur + release), rng_for('pad', round(f, 2), variant)
    tc = ctl(n)
    env = ahr(tc, attack, dur, release)
    cut = 380 * 2 ** (3.6 * _bright(bright, vel))
    tabs = tuple(table(f, lambda h, fh, c=c: 1 / h / (1 + (fh / c) ** 2) ** 1.1) for c in (cut * 0.5, cut * 1.9))
    return _ends(section(f, n, rng, tabs, env, np.clip(0.35 + motion * wander(tc, 0.45, rng), 0, 1), players, 8.0, 0.03,
                         (4.5, 0.0012, 0.3), width, 3.0), 0.02)


@voice('sustain', 'C2', 'C7', ref_dur=2.0)
def glass_pad(f, dur, attack=1.1, release=1.8, vel=0.8, variant=0, shimmer=0.3, width=1.0):
    """Cold, clear, almost sine: ice, stars, menus, memory."""
    n, rng = _n(dur + release), rng_for('glasspad', round(f, 2), variant)
    tc = ctl(n)
    env = ahr(tc, attack, dur, release)
    low = table(f, lambda h, fh: np.exp(-1.5 * (h - 1)))
    out = section(f, n, rng, (low,), env, None, 5, 5.0, 0.05, (4, 0.001, 0.3), width)
    if shimmer and f * 2 < 6000:
        high = table(f * 2, lambda h, fh: np.exp(-1.7 * (h - 1)))
        out += shimmer * section(f * 2, n, rng, (high,), env * np.clip(0.6 + 0.5 * wander(tc, 0.7, rng), 0, 1.6), None,
                                 4, 6.0, 0.1, (4, 0.001, 0.3), width)
    return _ends(out, 0.02)


@voice('pluck', 'A1', 'C7', ref='D4', ref_dur=0.6)
def pluck_synth(f, dur=0.6, bright=0.5, vel=0.8, variant=0, width=0.6):
    """Filtered synth pluck for arpeggios: machines, neon, code."""
    n, rng = _n(dur), rng_for('plucksynth', round(f, 2), variant)
    tc = ctl(n)
    cut = 500 * 2 ** (3.8 * _bright(bright, vel))
    tabs = tuple(table(f, lambda h, fh, c=c: 1 / h / (1 + (fh / c) ** 2) ** 1.2) for c in (cut * 0.3, cut * 1.6))
    env = ramp(tc, 0, 0.003) * np.exp(-tc / (dur * 0.38))
    return _ends(section(f, n, rng, tabs, env, np.exp(-tc / 0.09), 3, 6.0, 0.0, (5, 0, 1), width, 0.5), 0.04)


@voice('sustain', 'C1', 'C4', ref='D2', ref_dur=0.6)
def synth_bass(f, dur, bright=0.45, vel=0.8, variant=0, drive=1.6, release=0.07, bite=1.0):
    """Growling mono bass with a closing filter: pursuit, industry, engines."""
    n = _n(dur + release)
    tc = ctl(n)
    cut = 300 * 2 ** (3.8 * _bright(bright, vel))
    tabs = tuple(table(f, lambda h, fh, c=c: 1 / h / (1 + (fh / c) ** 2) ** 1.2) for c in (cut * 0.35, cut * 1.8))
    blend = np.clip(0.25 + 0.75 * bite * np.exp(-tc / 0.13), 0, 1)
    ph = phase(np.full(len(tc), f), n)
    x = read(tabs, ph, up(blend, n)) + 0.55 * read((tabs[0],), ph * 1.0035 + 0.3) + 0.6 * np.sin(2 * np.pi * ph)
    return _ends(saturate(x * up(ahr(tc, 0.004, dur, release), n) * 0.6, drive), 0.01)


@voice('sustain', 'C1', 'C3', ref='D2', ref_dur=0.8)
def sub(f, dur, attack=0.02, release=0.12, vel=0.8, variant=0):
    """Almost pure low sine with enough second harmonic to survive small speakers."""
    n = _n(dur + release)
    p = 2 * np.pi * f * np.arange(n) / SR
    return (np.sin(p) + 0.22 * np.sin(2 * p) + 0.07 * np.sin(3 * p)) * up(ahr(ctl(n), attack, dur, release), n)


def _synth_lead(notes, variant=0, bright=0.55, attack=0.012, release=0.12, glide=0.05, vibrato=1.0):
    cut = 700 * 2 ** (3.0 * bright)

    def tabs(f):
        return tuple(table(f, lambda h, fh, c=c: (1 / h) * (1 + 0.5 * (h % 2 == 1)) / (1 + (fh / c) ** 2))
                     for c in (cut * 0.6, cut * 1.9))
    return np.stack([solo([(a, d, f * 2 ** (c / 1200), v) for a, d, f, v in notes], tabs,
                          rng_for('lead', notes, variant), attack=attack, release=release, glide=glide,
                          vib=(5.6, 0.006 * vibrato, 0.25), dip=0.1, swell=0.1, bright=0.5, wobble=0.5)[0]
                     for c in (-5, 5)])


@voice('sustain', 'C3', 'C7', ref_dur=0.8, phrase=_synth_lead)
def lead(f, dur, vel=0.8, variant=0, **kw):
    """Singing synth lead: neon, machines, final forms."""
    return _single(_synth_lead, f, dur, vel, variant, 0.55, kw)


def _cabinet(f):
    g = 1 / (1 + (f / 4600) ** 6) ** 0.5 * (f / 95) ** 2 / (1 + (f / 95) ** 2)
    return g * (0.8 + resonances(f, [(130, 0.4, 90), (900, 0.15, 700), (2700, 0.9, 1700)]))


def _guitar_lead(notes, variant=0, drive=9.0, bright=0.6, attack=0.006, release=0.10, glide=0.05, vibrato=1.0):
    sig, amp, _ = solo(notes, lambda f: (table(f, lambda h, fh: 1 / h ** 1.2 * np.exp(-fh / 1500), 9000),
                                         table(f, lambda h, fh: 1 / h ** 0.8 * np.exp(-fh / 3500), 9000)),
                       rng_for('elead', notes, variant), attack=attack, release=release, glide=glide,
                       vib=(5.8, 0.010 * vibrato, 0.18), scoop=0.010, dip=0.15, swell=0.05, bright=bright)
    # The amplifier squashes the level, so the note's own shape is put back after it.
    return _ends(shape_with(saturate(sig, drive) * np.clip(amp, 0, 1.4) ** 0.5, _cabinet), 0.03)


@voice('sustain', 'E3', 'E6', ref='D4', ref_dur=0.8, phrase=_guitar_lead)
def lead_guitar(f, dur, vel=0.8, variant=0, **kw):
    """Overdriven solo guitar: defiance over a boss theme."""
    return _single(_guitar_lead, f, dur, vel, variant, 0.6, kw)


@voice('sustain', 'B0', 'E4', ref='E2', ref_dur=0.4)
def power_guitar(f, dur, mute=0.0, vel=0.8, variant=0, drive=14.0, fifth=True):
    """Distorted rhythm guitars, double-tracked left and right. `mute` 1 = palm-muted chug, 0 = open chord."""
    release = 0.05
    n = _n(dur + release)
    t = np.arange(n) / SR
    sides = []
    for side in range(2):
        rng = rng_for('power', round(f, 2), variant, side)
        x = np.zeros(n)
        for r, a in ((1, 1.0), (1.4983, 0.85), (2, 0.6)) if fifth else ((1, 1.0),):
            g = f * r * 2 ** (rng.normal(0, 3) / 1200)
            tab = table(g, lambda h, fh: np.abs(np.sin(np.pi * h * 0.11)) / h ** 0.8 * np.exp(-fh / 3200), 7000)
            dull = table(g, lambda h, fh: 1 / h ** 1.3 * np.exp(-fh / 700), 7000)
            x += a * read((dull, tab), g * t + rng.random(), np.exp(-t / (0.05 if mute else 0.6)))
        fade = np.exp(-t * (13.0 * mute + 0.9)) * np.clip(t / 0.002, 0, 1)
        pick = banded(n, rng, [(700, 3500, 0.35, 90)], stereo=False)[0]
        y = saturate((x + pick) * fade * (0.6 + 0.5 * vel), drive)
        sides.append(shape_with(y * np.clip((n / SR - t) / release, 0, 1) * np.exp(-t * 5.0 * mute), _cabinet))
    a, b = sides
    return _ends(np.stack([a + 0.12 * b, b + 0.12 * a]), 0.01)


@voice('sustain', 'C2', 'C8', ref_dur=0.4)
def chip(f, dur, duty=0.25, vel=0.8, variant=0, release=0.02, vibrato=0.0, decay=0.0):
    """Console pulse wave without the aliasing: retro games on purpose. `duty` 0.5, 0.25 or 0.125."""
    n = _n(dur + release)
    tc = ctl(n)
    tab = table(f, lambda h, fh: np.sin(np.pi * h * duty) / h, 16000)
    v = 0.006 * vibrato * ramp(tc, 0.18, 0.1) * np.sin(2 * np.pi * 6 * tc)
    return read((tab,), phase(f * (1 + v), n)) * up(ahr(tc, 0.002, dur, release) * np.exp(-decay * tc), n)


@voice('sustain', 'C1', 'C6', ref='D3', ref_dur=0.4)
def chip_tri(f, dur, vel=0.8, variant=0, release=0.015):
    """Console triangle wave: retro bass and soft leads."""
    n = _n(dur + release)
    tab = table(f, lambda h, fh: np.where(h % 2 == 1, np.where(h % 4 == 1, 1.0, -1.0) / h ** 2, 0.0), 16000)
    return read((tab,), f * np.arange(n) / SR) * up(ahr(ctl(n), 0.002, dur, release), n)

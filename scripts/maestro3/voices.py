"""Maestro 3.0 pitched instruments: 87 calibrated voices including legato orchestral sections,
multi-formant vowel-morphing choir, grand piano with sympathetic pedal resonance, tube-driven
symphonic-rock guitars, electric bass, glassy synth_arp, war_horns, brass_stab and strings_high.

    strings('D4', 3.0, bright=0.4, vel=0.7)
    strings.phrase([(0, 1.5, 'D5', .85, ''), (1.5, 1.5, 'A5', .95, '^v')])
    choir.phrase([(0, 2.0, 'A4', .9, ''), (2.0, 2.0, 'C5', .95, '')], open_vowel=(.3, .95), syllable='da')
"""
from __future__ import annotations

import numpy as np

from .core import (banded, ctl, is_draft, modal, phase, ramp, read, resonances, rng_for, section, section_phrase,
                   shape_with, solo, table, up, voice, wander)
from .dsp import SR, ahr, db, saturate, tube_saturate


def _n(seconds: float) -> int:
    return max(64, int(round(SR * seconds)))


def _bright(bright: float, vel: float) -> float:
    return float(np.clip(bright + 0.6 * (vel - 0.8), 0.0, 1.1))


def _ends(x: np.ndarray, fade: float = 0.06) -> np.ndarray:
    """Cosine fade over the last moments so nothing stops dead."""
    n = x.shape[-1]
    k = min(n, int(fade * SR))
    if k > 0:
        x[..., n - k:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, k + 1) / k)
    return x


def _single(play, f, dur, vel, variant, default, kw):
    kw = dict(kw)
    kw.setdefault('bright', default)
    kw['bright'] = float(np.clip(kw['bright'] + 0.6 * (vel - 0.8), 0.0, 1.1))
    return play(((0.0, float(dur), float(f), 0.8, ''),), variant=variant, **kw)


# ----------------------------------------------------------------------------------------- bowed strings

def _wood(scale: float):
    """Radiation of a violin-family body. `scale` 1 = violin, 0.7 viola, 0.45 cello, 0.3 bass."""
    def gain(f):
        x = np.maximum(f, 1.0) / scale
        g = 0.42 + resonances(x, [(275, 0.55, 90), (455, 0.75, 110), (560, 0.7, 120), (900, 0.4, 320),
                                  (1300, 0.35, 500), (2600, 0.75, 1900)])
        o = np.log2(x)
        g *= 1 + 0.16 * np.sin(19.3 * o + 1.0) + 0.11 * np.sin(31.7 * o + 2.2) + 0.07 * np.sin(53.1 * o)
        cut = 7200.0 * scale ** 0.35
        return g * (x / 150) ** 2 / (1 + (x / 150) ** 2) / (1 + (f / cut) ** 2) ** 0.9
    return gain


def _wood_key(scale: float):
    return ('wood', round(scale, 2))


def _family(f: float) -> float:
    return float(np.clip((f / 440.0) ** 0.55, 0.28, 1.0))


def _bow(bright: float):
    cut = 1300.0 * 2 ** (2.8 * bright)

    def tone(cut_now):
        return lambda h, fh: 1 / h / (1 + (fh / cut_now) ** 2) ** 0.6
    return tone(cut * 0.55), tone(cut * 1.7)


def _bow_tables(bright: float):
    b = round(float(np.clip(bright, 0.0, 1.15)), 2)
    dark, light = _bow(b)
    return lambda f: (table(f, dark, cache_key=('bow_d', b)), table(f, light, cache_key=('bow_l', b)))


def _strings_phrase(notes, variant=0, bright=0.55, attack=0.14, release=0.38, glide=0.05, players=7,
                    vibrato=1.0, width=0.85, sheen=0.0):
    rng = rng_for('strings_p', notes, variant)
    out, amp, pitch = section_phrase(
        notes, _bow_tables(bright), rng, players=players, cents=6.0, onset=min(0.032, attack * 0.35),
        attack=attack, release=release, glide=glide, vib=(5.6, 0.0085 * vibrato, 0.22),
        scoop=0.004, dip=0.22, swell=0.24, bright=0.52 + 0.15 * sheen, width=width, wobble=2.5)
    rosin = banded(out.shape[1], rng, [(1800, 6800, (0.013 + 0.007 * sheen) * (0.4 + bright), 0.0)]) * amp
    f0 = float(np.median(pitch))
    sc = 1.0 if sheen else _family(f0)
    return _ends(shape_with(out + rosin, _wood(sc), cache_key=_wood_key(sc)), 0.025)


@voice('sustain', 'C1', 'E7', ref_dur=1.5, phrase=_strings_phrase)
def strings(f, dur, bright=0.5, attack=0.35, release=0.9, vel=0.8, variant=0, players=7, vibrato=1.0,
            width=0.85):
    """A bowed section with legato phrasing: pads, swells, sung melodies in unison."""
    n, rng = _n(dur + release), rng_for('strings', round(f, 2), variant)
    tc = ctl(n)
    env = ahr(tc, attack, dur, release) ** 1.2
    b = _bright(bright, vel)
    tabs = _bow_tables(b)(f)
    blend = np.clip(0.25 + 0.6 * env + 0.08 * wander(tc, 2.0, rng), 0, 1)
    out = section(f, n, rng, tabs, env, blend, players, 6.0, min(0.05, attack * 0.4),
                  (5.7, 0.0085 * vibrato, 0.25), width)
    out += banded(n, rng, [(1800, 6500, 0.012 * (0.4 + b), 0.0)]) * up(env, n)
    sc = _family(f)
    return _ends(shape_with(out, _wood(sc), cache_key=_wood_key(sc)), 0.02)


def _strings_high_phrase(notes, variant=0, bright=0.68, attack=0.08, release=0.28, glide=0.05, players=7,
                         vibrato=1.1, width=0.85):
    return _strings_phrase(notes, variant=variant, bright=bright, attack=attack, release=release,
                           glide=glide, players=players, vibrato=vibrato, width=width, sheen=1.0)


@voice('sustain', 'C4', 'E7', ref='A5', ref_dur=1.2, phrase=_strings_high_phrase)
def strings_high(f, dur, bright=0.68, attack=0.08, release=0.35, vel=0.8, variant=0, players=7, vibrato=1.1,
                 width=0.85):
    """Gleaming high violin section with legato phrasing: soaring JRPG/boss melodies without low-mid mud."""
    n, rng = _n(dur + release), rng_for('strings_hi', round(f, 2), variant)
    tc = ctl(n)
    env = ahr(tc, attack, dur, release) ** 1.1
    b = _bright(bright, vel)
    tabs = _bow_tables(b)(f)
    blend = np.clip(0.35 + 0.58 * env + 0.08 * wander(tc, 2.2, rng), 0, 1)
    out = section(f, n, rng, tabs, env, blend, players, 6.5, min(0.03, attack * 0.35),
                  (5.8, 0.0095 * vibrato, 0.20), width)
    out += banded(n, rng, [(2200, 8200, 0.018 * (0.45 + b), 0.0)]) * up(env, n)
    return _ends(shape_with(out, _wood(1.0), cache_key=_wood_key(1.0)), 0.02)


@voice('sustain', 'C1', 'E7', ref_dur=1.5)
def tremolo(f, dur, bright=0.45, attack=0.15, release=0.25, vel=0.8, variant=0, rate=11.0, players=7, width=0.95):
    """Shivering repeated bows: suspense, cold, danger just out of sight."""
    n, rng = _n(dur + release), rng_for('tremolo', round(f, 2), variant)
    tc, t = ctl(n), np.arange(n) / SR
    env = ahr(tc, attack, dur, release)
    tabs = _bow_tables(_bright(bright, vel))(f)
    pcount = max(3, players // 2) if is_draft() and players > 3 else players
    out = np.zeros((2, n))
    for seat in np.linspace(-width, width, pcount):
        shake = 0.30 + 0.70 * np.abs(np.sin(np.pi * (rate * rng.uniform(0.88, 1.12) * t + rng.random()))) ** 0.7
        one = section(f, n, rng, tabs, env, 0.4 + 0.3 * env, 1, 7.0, 0.02, (5, 0.0, 0.2), 0)[0] * shake
        out[0] += one * np.cos((seat + 1) * np.pi / 4)
        out[1] += one * np.sin((seat + 1) * np.pi / 4)
    sc = _family(f)
    return _ends(shape_with(out * 1.9 / np.sqrt(pcount), _wood(sc), cache_key=_wood_key(sc)), 0.02)


@voice('sustain', 'C1', 'E7', ref_dur=0.15)
def spicc(f, dur, accent=1.0, vel=0.8, variant=0, bright=0.55, players=5, width=0.55):
    """Short off-the-string strokes: gallops, ostinatos, urgency. `dur` 0.08-0.25 s."""
    n, rng = _n(dur + 0.32), rng_for('spicc', round(f, 2), variant)
    tc = ctl(n)
    hold = max(0.03, dur * 0.55)
    env = ramp(tc, 0, 0.012) * np.where(tc < hold, 1.0, np.exp(-(tc - hold) / 0.055))
    blend = np.clip(1.05 * accent * np.exp(-tc / 0.10), 0, 1)
    tabs = _bow_tables(_bright(bright, vel * min(accent, 1.15)))(f)
    out = section(f, n, rng, tabs, env, blend, players, 5.0, 0.012, (5, 0, 1), width, 4.0)
    out += banded(n, rng, [(1200, 4200, 0.10, 45.0), (3500, 9000, 0.05, 80.0)], 0.003) * (0.5 + 0.6 * vel)
    sc = _family(f)
    return _ends(shape_with(out, _wood(sc), cache_key=_wood_key(sc)), 0.05) * (0.75 + 0.25 * accent)


@voice('pluck', 'C1', 'C7', ref_dur=0.8)
def pizz(f, dur=0.7, vel=0.8, variant=0, players=4):
    """Plucked section: mischief, tiptoe, light towns."""
    n, rng = _n(dur), rng_for('pizz', round(f, 2), variant)
    pcount = max(2, players // 2) if is_draft() and players > 2 else players
    out = np.zeros((2, n))
    for _ in range(pcount):
        late, g = int(rng.uniform(0, 0.014) * SR), f * 2 ** (rng.normal(0, 4) / 1200)
        modes = [(g * h, np.sin(np.pi * h * 0.22) / h ** 1.1 * np.exp(-g * h / (1500 + 2600 * vel)),
                  5.0 + 3.6 * h + g / 180) for h in range(1, 16)]
        out[:, late:] += modal(n - late, modes, rng, 0.6)
    out += banded(n, rng, [(200, 1500, 0.10, 70)]) * vel
    sc = min(1.0, _family(f) * 1.1)
    return _ends(shape_with(out / np.sqrt(pcount), _wood(sc), cache_key=_wood_key(sc)), 0.05)


def _bowed_solo(name, scale, bright, attack, glide, noise):
    def play(notes, variant=0, bright=bright, attack=attack, release=0.22, glide=glide, vibrato=1.0):
        rng = rng_for(name, notes, variant)
        sig, amp, _ = solo(notes, _bow_tables(bright), rng, attack=attack, release=release, glide=glide,
                           vib=(5.5, 0.0105 * vibrato, 0.22), scoop=0.006, dip=0.22, swell=0.35, bright=0.5)
        hair = banded(len(sig), rng, [(1500, 6000, noise, 0.0)], stereo=False)[0] * amp
        return _ends(shape_with(sig + hair, _wood(scale), cache_key=_wood_key(scale)), 0.03)
    return play


_violin = _bowed_solo('violin', 1.0, 0.62, 0.07, 0.07, 0.020)
_viola = _bowed_solo('viola', 0.72, 0.52, 0.08, 0.08, 0.020)
_cello = _bowed_solo('cello', 0.46, 0.55, 0.09, 0.09, 0.022)


@voice('sustain', 'G3', 'A7', ref_dur=1.2, phrase=_violin)
def violin(f, dur, vel=0.8, variant=0, **kw):
    """Solo violin with pitch-tracked phrasing. Sweet above A4, throaty below."""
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
        tabs_of = lambda f: (table(f, dark, cache_key=(name, 'd')), table(f, light, cache_key=(name, 'l')))
        sig, amp, pitch = solo(notes, tabs_of, rng, attack=attack, release=release, glide=glide,
                               vib=(vib[0], vib[1] * vibrato, vib[2]), scoop=scoop, dip=0.30, swell=0.25, bright=bright)
        f0 = float(np.median(pitch))
        sig = sig + banded(len(sig), rng, [(max(500.0, f0 * 1.4), 6500, air * breath, 0.0)], stereo=False)[0] * amp ** 0.7
        if chiff:
            for item in notes:
                a, _, f, v = item[:4]
                i = int(a * SR)
                k = min(len(sig) - i, int(0.09 * SR))
                if k > 16:
                    sig[i:i + k] += banded(k, rng, [(f * 1.6, f * 3.4, chiff * v * breath, 45.0)], 0.006, False)[0]
        return _ends(shape_with(sig, formants, cache_key=(name, 'formant')) if formants else sig, 0.03)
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


def _brass_tables(centre: float, steep: float = 2.6):
    dark, light = _brass(centre, steep)
    c = int(round(centre))
    return lambda f: (table(f, dark, cache_key=('brass_d', c)), table(f, light, cache_key=('brass_l', c)))


def _brass_solo(name, centre, attack, vib):
    tabs_of = _brass_tables(centre)

    def play(notes, variant=0, bright=0.6, attack=attack, release=0.12, glide=0.045, vibrato=1.0):
        rng = rng_for(name, notes, variant)
        sig, amp, _ = solo(notes, tabs_of, rng, attack=attack, release=release,
                           glide=glide, vib=(5.0, vib * vibrato, 0.40), scoop=0.012, dip=0.40, swell=0.30,
                           bright=bright)
        return _ends(sig + banded(len(sig), rng, [(900, 4000, 0.007, 0.0)], stereo=False)[0] * amp, 0.025)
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
    tabs = _brass_tables(centre)(f)
    b = _bright(bright, vel)
    blend = np.clip((b + 0.28 * np.exp(-tc / 0.11)) * ramp(tc, 0.008, attack * 2.0 + 0.025) * (0.42 + 0.58 * env), 0, 1)
    return _ends(section(f, n, rng, tabs, env, blend, players, 5.0, 0.016,
                         (4.8, 0.0024, 0.38), width), 0.02)


def _brass_section_phrase(name, centre, default_bright, default_attack, default_release, default_players, default_width, vib_depth):
    tabs_of = _brass_tables(centre)

    def play(notes, variant=0, bright=default_bright, attack=default_attack, release=default_release,
             glide=0.038, players=default_players, width=default_width, vibrato=1.0):
        rng = rng_for(name + '_p', notes, variant)
        out, amp, _ = section_phrase(
            notes, tabs_of, rng, players=players, cents=5.0, onset=0.016, attack=attack, release=release,
            glide=glide, vib=(4.9, vib_depth * vibrato, 0.35), scoop=0.010, dip=0.34, swell=0.28,
            bright=bright, width=width, wobble=2.0)
        air = banded(out.shape[1], rng, [(900, 4200, 0.006, 0.0)]) * amp
        return _ends(out + air, 0.025)
    return play


_horns_p = _brass_section_phrase('horns', 640.0, 0.65, 0.055, 0.24, 4, 0.60, 0.0024)
_low_brass_p = _brass_section_phrase('low_brass', 560.0, 0.60, 0.045, 0.22, 4, 0.52, 0.0018)
_trumpets_p = _brass_section_phrase('trumpets', 1450.0, 0.62, 0.028, 0.16, 3, 0.52, 0.0042)


@voice('sustain', 'F2', 'F5', ref='A3', phrase=_horns_p)
def horns(f, dur, bright=0.65, attack=0.06, release=0.25, vel=0.8, variant=0, players=4, width=0.6):
    """Four French horns with legato phrasing: heroic themes, wide chords, rips and falls."""
    return _brass_section('horns', f, dur, 640.0, bright, attack, release, vel, variant, players, width)


@voice('sustain', 'E1', 'Bb4', ref='D2', phrase=_low_brass_p)
def low_brass(f, dur, bright=0.6, attack=0.045, release=0.22, vel=0.8, variant=0, players=4, width=0.5):
    """Trombones and tuba with legato phrasing: threat, weight, stabs under a boss."""
    return _brass_section('low_brass', f, dur, 560.0, bright, attack, release, vel, variant, players, width)


@voice('sustain', 'E3', 'C6', phrase=_trumpets_p)
def trumpets(f, dur, bright=0.6, attack=0.03, release=0.16, vel=0.8, variant=0, players=3, width=0.5):
    """Three trumpets with legato phrasing: fanfares, stabs, heroic themes."""
    return _brass_section('trumpets', f, dur, 1450.0, bright, attack, release, vel, variant, players, width)


@voice('sustain', 'C2', 'C6', ref='A3', ref_dur=0.4)
def brass_stab(f, dur=0.4, bright=0.82, vel=0.8, variant=0, players=5, width=0.70):
    """Crisp orchestral tutti brass punch (horns + trumpets + trombones): boss accents and fanfares."""
    n, rng = _n(dur + 0.22), rng_for('bstab', round(f, 2), variant)
    tc = ctl(n)
    env = ramp(tc, 0.0, 0.014) * (0.70 + 0.45 * np.exp(-tc / 0.09)) * (1 - ramp(tc, dur, 0.18))
    b = _bright(bright, vel)
    blend = np.clip(b * (0.55 + 0.45 * np.exp(-tc / 0.08)), 0, 1)
    out = section(f, n, rng, _brass_tables(1100.0)(f), env, blend, players, 6.5, 0.008, (5, 0.002, 0.3), width)
    if f > 90:
        out += 0.45 * section(f * 0.5, n, rng, _brass_tables(540.0)(f * 0.5), env, blend * 0.85, 3, 5.0, 0.010,
                              (4.5, 0.001, 0.3), width * 0.8)
    out += banded(n, rng, [(1200, 5500, 0.05 * vel, 90.0)], 0.001)
    return _ends(out, 0.03)


def _war_horns_p(notes, variant=0, bright=0.68, attack=0.075, release=0.32, glide=0.06, players=6, width=0.80):
    rng = rng_for('warhorns_p', notes, variant)
    tabs_of = _brass_tables(480.0, steep=2.3)
    out, amp, _ = section_phrase(
        notes, tabs_of, rng, players=players, cents=8.5, onset=0.024, attack=attack, release=release,
        glide=glide, vib=(4.4, 0.0025, 0.40), scoop=0.022, dip=0.30, swell=0.35, bright=bright, width=width, wobble=3.5)
    return _ends(saturate(out * 0.85, 1.35) + banded(out.shape[1], rng, [(180, 1200, 0.015, 0.0)]) * amp, 0.03)


@voice('sustain', 'E1', 'E4', ref='A2', ref_dur=1.6, phrase=_war_horns_p)
def war_horns(f, dur, bright=0.68, attack=0.08, release=0.35, vel=0.8, variant=0, players=6, width=0.80):
    """Monumental unison war horns with gravelly brass flare: raid openings, dragon calls, siege marches."""
    n, rng = _n(dur + release), rng_for('warhorns', round(f, 2), variant)
    tc = ctl(n)
    env = ahr(tc, attack, dur, release) * (0.82 + 0.20 * np.exp(-tc / 0.30))
    b = _bright(bright, vel)
    blend = np.clip((b + 0.25 * np.exp(-tc / 0.16)) * ramp(tc, 0.01, attack * 2.0 + 0.04), 0, 1)
    out = section(f, n, rng, _brass_tables(480.0, steep=2.3)(f), env, blend, players, 8.5, 0.024,
                  (4.4, 0.0025, 0.40), width, 3.5)
    if f > 65:
        out += 0.32 * section(f * 0.5, n, rng, _brass_tables(340.0)(f * 0.5), env, blend * 0.75, 2, 6.0, 0.028,
                              (4.0, 0.001, 0.4), width * 0.7)
    return _ends(saturate(out * 0.85, 1.35), 0.03)


# ----------------------------------------------------------------------------------- voices and organ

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

# Subtle consonant attack profiles (low Hz, high Hz, level, decay/s, pre-vowel ms)
_SYLLABLES = {
    'da': ([(200, 900, 0.24, 75), (1400, 4200, 0.16, 95)], 0.018),
    'ta': ([(1800, 6500, 0.26, 110), (700, 2200, 0.12, 85)], 0.022),
    'ra': ([(350, 1600, 0.22, 42), (1600, 4200, 0.14, 65)], 0.028),
    'la': ([(280, 1400, 0.20, 38), (2200, 4500, 0.10, 55)], 0.025),
    'ma': ([(160, 520, 0.26, 30), (900, 2200, 0.09, 50)], 0.032),
    'sa': ([(3800, 9500, 0.24, 38), (2200, 4500, 0.08, 45)], 0.045),
}


def throat(f0: float, vowel: float, shift: float = 1.0):
    """Filter of a singer at pitch `f0`; vowel 0 'oo', 0.5 'oh', 1 'ah'. `shift` offsets vocal-tract length."""
    who = 'bass' if f0 < 150 else 'tenor' if f0 < 262 else 'alto' if f0 < 440 else 'soprano'
    u, o, a = _VOWELS[who]
    v = float(np.clip(vowel, 0, 1)) * 2
    lo, hi, w = (u, o, v) if v < 1 else (o, a, v - 1)
    peaks = []
    for i, (p, q) in enumerate(zip(lo, hi)):
        c, d, b = (p[k] * (1 - w) + q[k] * w for k in range(3))
        c *= shift
        if i == 0:
            c = max(c, f0 * 1.03)
        peaks.append((c, db(d) * (c / 500) ** 0.5, b * 2.2))
    return lambda f: 0.02 + resonances(f, peaks)


def _throat_key(f0: float, vowel: float, shift: float = 1.0):
    who = 'bass' if f0 < 150 else 'tenor' if f0 < 262 else 'alto' if f0 < 440 else 'soprano'
    # Bucket f0 when F1 tracks f0, otherwise vocal-tract voice type + rounded vowel + shift is exact.
    return ('throat', who, int(round(f0 / 12.0)), round(float(vowel), 2), round(float(shift), 2))


def _choir_shape_morph(sig: np.ndarray, f0: float, v0: float, v1: float, shift: float, curve: np.ndarray | None = None):
    """Apply vocal-tract formant filter, smoothly morphing vowel `v0 -> v1` if they differ."""
    if abs(v1 - v0) < 0.03:
        return shape_with(sig, throat(f0, v0, shift), cache_key=_throat_key(f0, v0, shift))
    a = shape_with(sig, throat(f0, v0, shift), cache_key=_throat_key(f0, v0, shift))
    b = shape_with(sig, throat(f0, v1, shift), cache_key=_throat_key(f0, v1, shift))
    w = curve if curve is not None else np.linspace(0.0, 1.0, sig.shape[-1])
    return a * (1.0 - w) + b * w


def _choir_vowel_pair(open_vowel):
    if isinstance(open_vowel, (tuple, list)):
        return float(open_vowel[0]), float(open_vowel[1])
    v = float(open_vowel)
    return v, v


def _choir_phrase(notes, variant=0, open_vowel=0.75, syllable='', attack=0.10, release=0.35, glide=0.06,
                  players=9, width=0.90, vibrato=1.0):
    rng = rng_for('choir_p', notes, variant)
    v0, v1 = _choir_vowel_pair(open_vowel)
    v_mid = 0.5 * (v0 + v1)
    b = 1550 * 2 ** (1.4 * _bright(0.5 + 0.3 * v_mid, 0.85))
    b_k = int(round(b / 50.0))
    tabs_of = lambda f: (
        table(f, lambda h, fh: 1 / h ** 0.8 / (1 + (fh / (b * 0.45)) ** 2) ** 0.6, cache_key=('ch_d', b_k)),
        table(f, lambda h, fh: 1 / h ** 0.55 / (1 + (fh / (b * 1.6)) ** 2) ** 0.6, cache_key=('ch_l', b_k)),
    )
    # Group choir into 3 distinct vocal-tract formant bands (left/center/right) for human spread at 3x speed.
    groups = 2 if is_draft() else 3
    per_g = max(1, (players + groups - 1) // groups)
    shifts = np.linspace(0.94, 1.06, groups)
    syl = _SYLLABLES.get(str(syllable).lower())
    out = None
    amp = None
    for g_idx, sh in enumerate(shifts):
        sub, amp_g, pitch_g = section_phrase(
            notes, tabs_of, rng, players=per_g, cents=9.5, onset=min(0.055, attack * 0.45),
            attack=attack, release=release, glide=glide, vib=(5.2, 0.0075 * vibrato, 0.30),
            scoop=0.008, dip=0.20, swell=0.28, bright=0.45 + 0.35 * v_mid, width=width, wobble=4.5)
        w = np.linspace(0.0, 1.0, sub.shape[1]) ** 0.7 if abs(v1 - v0) >= 0.03 else None
        shaped = _choir_shape_morph(sub, float(np.median(pitch_g)), v0, v1, float(sh), w)
        out = shaped if out is None else out + shaped
        amp = amp_g
    out /= np.sqrt(groups)
    out += banded(out.shape[1], rng, [(500, 5200, 0.022, 0.0)]) * amp
    if syl:
        bands_s, _ = syl
        for item in notes:
            a, _, _, vel = item[:4]
            i = int(a * SR)
            k = min(out.shape[1] - i, int(0.11 * SR))
            if k > 16:
                out[:, i:i + k] += banded(k, rng, bands_s, 0.003) * (0.45 * vel)
    return _ends(out, 0.03)


@voice('sustain', 'E2', 'C6', ref_dur=2.0, phrase=_choir_phrase)
def choir(f, dur, open_vowel=0.5, syllable='', attack=0.6, release=1.0, vel=0.8, variant=0, players=9, width=0.9):
    """Multi-formant stereo choir with legato phrasing, vowel morphing `open_vowel=(.2,.95)` and optional `syllable`."""
    n, rng = _n(dur + release), rng_for('choir', round(f, 2), variant)
    tc = ctl(n)
    env = ahr(tc, attack, dur, release) ** 1.15
    v0, v1 = _choir_vowel_pair(open_vowel)
    v_mid = 0.5 * (v0 + v1)
    b = 1500 * 2 ** (1.4 * _bright(0.5 + 0.3 * v_mid, vel))
    b_k = int(round(b / 50.0))
    dark = table(f, lambda h, fh: 1 / h ** 0.8 / (1 + (fh / (b * 0.45)) ** 2) ** 0.6, cache_key=('ch_d', b_k))
    light = table(f, lambda h, fh: 1 / h ** 0.55 / (1 + (fh / (b * 1.6)) ** 2) ** 0.6, cache_key=('ch_l', b_k))
    # Split ensemble into 3 vocal-tract sub-groups (left, center, right) with distinct formant shifts.
    groups = 2 if is_draft() else 3
    per_g = max(1, (players + groups - 1) // groups)
    shifts = np.linspace(0.94, 1.06, groups)
    w_morph = up(ramp(tc, 0.0, max(dur * 0.75, 0.15)), n) if abs(v1 - v0) >= 0.03 else None
    out = np.zeros((2, n))
    for g_idx, sh in enumerate(shifts):
        sub = section(f, n, rng, (dark, light), env, np.clip(0.15 + 0.7 * env, 0, 1), per_g, 9.5,
                      min(0.085, attack * 0.4), (5.2, 0.0075, 0.35), width, 5.0)
        sub += banded(n, rng, [(400, 5000, 0.04, 0.0)]) * up(env, n)
        out += _choir_shape_morph(sub, f, v0, v1, float(sh), w_morph)
    out /= np.sqrt(groups)
    syl = _SYLLABLES.get(str(syllable).lower())
    if syl:
        k = min(n, int(0.11 * SR))
        out[:, :k] += banded(k, rng, syl[0], 0.003) * (0.42 * vel)
    return _ends(out, 0.025)


def _singer(notes, variant=0, vowel=0.8, attack=0.09, release=0.25, glide=0.09, vibrato=1.0, bright=0.5):
    rng = rng_for('soprano', notes, variant)
    v0, v1 = _choir_vowel_pair(vowel)
    tabs_of = lambda f: (
        table(f, lambda h, fh: 1 / h ** 0.9 / (1 + (fh / 1400) ** 2), cache_key='sing_d'),
        table(f, lambda h, fh: 1 / h ** 0.5 / (1 + (fh / 4200) ** 2), cache_key='sing_l'),
    )
    sig, amp, pitch = solo(notes, tabs_of, rng, attack=attack, release=release, glide=glide,
                           vib=(5.6, 0.013 * vibrato, 0.25), scoop=0.012, dip=0.12, swell=0.40, bright=bright)
    sig = sig + banded(len(sig), rng, [(980, 6500, 0.022, 0.0)], stereo=False)[0] * amp
    f0 = float(np.median(pitch))
    return _ends(_choir_shape_morph(sig, f0, v0, v1, 1.0), 0.03)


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
        pipe = table(f * r, lambda h, fh: 1 / h ** 2.1 * np.exp(-fh / 6000), cache_key='org_p')
        out += a * section(f * r, n, rng, (pipe,), env, None, 2, 1.8, 0.012, (6, 0.0025 * tremulant, 0.1), 0.8, 0.8)
    if reed:
        reeds = table(f, lambda h, fh: 1 / h ** 0.6 * np.exp(-fh / 2600), cache_key='org_r')
        out += reed * section(f, n, rng, (reeds,), env, None, 2, 2.5, 0.012, (6, 0, 0.1), 0.5, 0.8)
    return _ends(out + banded(n, rng, [(f * 2, f * 6 + 800, 0.10, 40.0)], 0.004), 0.02)


# ------------------------------------------------------------------------------- piano and plucked strings

@voice('pluck', 'A0', 'C8', ref_dur=2.0)
def piano(f, dur=2.4, bright=0.55, vel=0.8, variant=0, felt=0.0, pedal=0.45):
    """Concert grand piano with sympathetic `pedal` resonance & undamped high strings. `felt` 1 = soft upright."""
    n, rng = _n(dur), rng_for('piano', round(f, 2), variant)
    m = 69 + 12 * np.log2(f / 440)
    stiff = max(1.2e-4, 2.5e-4 * np.exp(0.055 * (m - 57)))
    b = np.clip(_bright(bright, vel) * (1 - 0.45 * felt), 0.05, 1.15)
    cut = (780 + 3800 * b ** 1.38) * (f / 262) ** 0.25
    # Real grand pianos have no dampers above ~C6 (MIDI 84), letting high cascades bloom like crystal.
    undamped = 0.68 if m >= 84 else 1.0
    base = 0.52 * (f / 262) ** 0.72 * (1 + 0.6 * felt) * undamped
    modes = []
    max_h = 16 if is_draft() else 34
    for h in range(1, max_h):
        fh = f * h * np.sqrt(1 + stiff * h * h)
        a = (0.25 + abs(np.sin(np.pi * h * 0.123))) / h ** 0.55 * np.exp(-fh / cut) * (fh / (fh + 70))
        if fh > 15500 or a < 2e-4:
            break
        d = base * (1 + 0.20 * h + 0.012 * h * h)
        c = 2 ** (rng.normal(0, 0.45) / 1200)
        modes += [(fh * c, a * 0.78, 2.3 * d), (fh / c * 1.00015, a * 0.34, 0.55 * d)]
    # Sympathetic string resonance when the sustain pedal is open (octave, 12th and double-octave bloom).
    if pedal > 0 and f < 2200:
        sym_a = 0.075 * pedal * (1.0 - 0.5 * felt)
        for mult, rel, dec in ((2.0, 1.0, 0.45), (3.0, 0.55, 0.65), (4.0, 0.30, 0.90)):
            if f * mult < 10000:
                modes.append((f * mult * rng.normal(1.0, 0.0003), sym_a * rel, base * dec))
    out = modal(n, modes, rng, 0.55, 0.0011 + 0.004 * felt)
    knock = banded(n, rng, [(60, 260, 0.05 + 0.05 * felt, 38), (900, 4200, 0.038 * b, 130)], 0.0007)
    lean = np.clip((m - 60) / 60, -0.4, 0.4)
    return _ends((out + knock * (0.4 + 0.6 * vel)) * [[1 - lean], [1 + lean]], min(0.14, dur * 0.3))


def plucked(name, f, dur, vel, variant, *, pick, slope, cut, damp, stiff=5e-5, body=None, body_key=None,
            noise=0.06, noise_band=(900, 4500), pair=0.8, width=0.35, attack=0.0015):
    """Any plucked string. `pick` = pluck position (0..0.5), `slope` = harmonic falloff, `cut` = brightness Hz."""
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
        out = shape_with(out, body, cache_key=body_key or (name, 'body'))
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
                                                                   (3000, 0.5, 2600)]), cache_key='harps_body')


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


@voice('pluck', 'B0', 'G3', ref='E2', ref_dur=0.7)
def electric_bass(f, dur=1.2, vel=0.8, variant=0, pick=0.55, drive=1.5):
    """Electric bass guitar (fingered 0 to picked 1): punchy JRPG/rock low end with crisp string bite."""
    x = plucked('ebass', f, dur, vel, variant, pick=0.22 - 0.10 * pick, slope=0.82 - 0.18 * pick,
                cut=1600 + 2600 * pick, damp=(1.1, 0.35, 1.4), stiff=4e-5,
                body=lambda z: 0.75 + resonances(z, [(95, 0.6, 55), (240, 0.35, 120), (850, 0.40 * pick, 500),
                                                     (2200, 0.32 * pick, 1100)]),
                body_key=('ebass_body', round(pick, 1)),
                noise=0.04 + 0.08 * pick, noise_band=(900, 4200), width=0.06, attack=0.002)
    return _ends(tube_saturate(x * 0.7, drive=drive, asym=0.14, sag=0.08), min(0.06, dur * 0.25))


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
    out = section(f, n, rng, (table(f, _levels(1, .10, .16, .03, .04), cache_key='glass'),),
                  env * (1 + 0.10 * np.sin(27 * tc)), None, 3, 2.5, 0.06, (4.4, 0.0018, 0.2), 0.7, 3.0)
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
    ck = int(round(cut / 40.0))
    tabs = tuple(table(f, lambda h, fh, c=c: 1 / h / (1 + (fh / c) ** 2) ** 1.1, cache_key=('pad', ck, idx))
                 for idx, c in enumerate((cut * 0.5, cut * 1.9)))
    return _ends(section(f, n, rng, tabs, env, np.clip(0.35 + motion * wander(tc, 0.45, rng), 0, 1), players, 8.0, 0.03,
                         (4.5, 0.0012, 0.3), width, 3.0), 0.02)


@voice('sustain', 'C2', 'C7', ref_dur=2.0)
def glass_pad(f, dur, attack=1.1, release=1.8, vel=0.8, variant=0, shimmer=0.3, width=1.0):
    """Cold, clear, almost sine: ice, stars, menus, memory."""
    n, rng = _n(dur + release), rng_for('glasspad', round(f, 2), variant)
    tc = ctl(n)
    env = ahr(tc, attack, dur, release)
    low = table(f, lambda h, fh: np.exp(-1.5 * (h - 1)), cache_key='gpad_l')
    out = section(f, n, rng, (low,), env, None, 5, 5.0, 0.05, (4, 0.001, 0.3), width)
    if shimmer and f * 2 < 6000:
        high = table(f * 2, lambda h, fh: np.exp(-1.7 * (h - 1)), cache_key='gpad_h')
        out += shimmer * section(f * 2, n, rng, (high,), env * np.clip(0.6 + 0.5 * wander(tc, 0.7, rng), 0, 1.6), None,
                                 4, 6.0, 0.1, (4, 0.001, 0.3), width)
    return _ends(out, 0.02)


@voice('pluck', 'A1', 'C7', ref='D4', ref_dur=0.6)
def pluck_synth(f, dur=0.6, bright=0.5, vel=0.8, variant=0, width=0.6):
    """Filtered synth pluck for arpeggios: machines, neon, code."""
    n, rng = _n(dur), rng_for('plucksynth', round(f, 2), variant)
    tc = ctl(n)
    cut = 500 * 2 ** (3.8 * _bright(bright, vel))
    ck = int(round(cut / 50.0))
    tabs = tuple(table(f, lambda h, fh, c=c: 1 / h / (1 + (fh / c) ** 2) ** 1.2, cache_key=('psyn', ck, idx))
                 for idx, c in enumerate((cut * 0.3, cut * 1.6)))
    env = ramp(tc, 0, 0.003) * np.exp(-tc / (dur * 0.38))
    return _ends(section(f, n, rng, tabs, env, np.exp(-tc / 0.09), 3, 6.0, 0.0, (5, 0, 1), width, 0.5), 0.04)


@voice('pluck', 'C2', 'C7', ref='A4', ref_dur=0.7)
def synth_arp(f, dur=0.75, bright=0.65, vel=0.8, variant=0, width=0.7):
    """Crystalline JRPG hybrid FM/analog arpeggio: glassy bell transient into a clean shimmering body."""
    n, rng = _n(dur), rng_for('synarp', round(f, 2), variant)
    t = np.arange(n) / SR
    b = _bright(bright, vel)
    # 2-operator FM bell ping (3:1 harmonic ratio) fading quickly into a warm detuned stereo triangle/saw body.
    mod_idx = (1.6 * b) * np.exp(-t / 0.065)
    fm_l = np.sin(2 * np.pi * f * 0.9985 * t + mod_idx * np.sin(2 * np.pi * f * 3.0 * t))
    fm_r = np.sin(2 * np.pi * f * 1.0015 * t + mod_idx * np.sin(2 * np.pi * f * 3.0 * t + 0.4))
    env = np.clip(t / 0.0018, 0, 1) * np.exp(-t / max(dur * 0.42, 0.08))
    out = np.stack([fm_l, fm_r]) * env
    # Subtle glass chime shimmer at octave+fifth
    out += 0.25 * modal(n, [(f * 2.0, 0.6 * b, 7.0), (f * 3.0, 0.35 * b, 11.0)], rng, width, 0.001)
    return _ends(out, min(0.05, dur * 0.25))


@voice('sustain', 'C1', 'C4', ref='D2', ref_dur=0.6)
def synth_bass(f, dur, bright=0.45, vel=0.8, variant=0, drive=1.6, release=0.07, bite=1.0):
    """Growling mono bass with closing filter & asymmetric tube warmth: pursuit, industry, bosses."""
    n = _n(dur + release)
    tc = ctl(n)
    cut = 300 * 2 ** (3.8 * _bright(bright, vel))
    ck = int(round(cut / 35.0))
    tabs = tuple(table(f, lambda h, fh, c=c: 1 / h / (1 + (fh / c) ** 2) ** 1.2, cache_key=('sbass', ck, idx))
                 for idx, c in enumerate((cut * 0.35, cut * 1.8)))
    blend = np.clip(0.25 + 0.75 * bite * np.exp(-tc / 0.13), 0, 1)
    ph = phase(np.full(len(tc), f), n)
    x = read(tabs, ph, up(blend, n)) + 0.55 * read((tabs[0],), ph * 1.0035 + 0.3) + 0.6 * np.sin(2 * np.pi * ph)
    return _ends(tube_saturate(x * up(ahr(tc, 0.004, dur, release), n) * 0.6, drive=drive, asym=0.14, sag=0.06), 0.01)


@voice('sustain', 'C1', 'C3', ref='D2', ref_dur=0.8)
def sub(f, dur, attack=0.02, release=0.12, vel=0.8, variant=0):
    """Almost pure low sine with enough second harmonic to survive small speakers."""
    n = _n(dur + release)
    p = 2 * np.pi * f * np.arange(n) / SR
    return (np.sin(p) + 0.22 * np.sin(2 * p) + 0.07 * np.sin(3 * p)) * up(ahr(ctl(n), attack, dur, release), n)


def _synth_lead(notes, variant=0, bright=0.55, attack=0.012, release=0.12, glide=0.05, vibrato=1.0):
    cut = 700 * 2 ** (3.0 * bright)
    ck = int(round(cut / 60.0))

    def tabs(f):
        return tuple(table(f, lambda h, fh, c=c: (1 / h) * (1 + 0.5 * (h % 2 == 1)) / (1 + (fh / c) ** 2),
                           cache_key=('slead', ck, idx))
                     for idx, c in enumerate((cut * 0.6, cut * 1.9)))
    return np.stack([solo([(item[0], item[1], item[2] * 2 ** (c / 1200), item[3], item[4] if len(item) > 4 else '')
                           for item in notes], tabs, rng_for('lead', notes, variant), attack=attack, release=release,
                          glide=glide, vib=(5.6, 0.006 * vibrato, 0.25), dip=0.1, swell=0.1, bright=0.5, wobble=0.5)[0]
                     for c in (-5, 5)])


@voice('sustain', 'C3', 'C7', ref_dur=0.8, phrase=_synth_lead)
def lead(f, dur, vel=0.8, variant=0, **kw):
    """Singing synth lead: neon, machines, final forms."""
    return _single(_synth_lead, f, dur, vel, variant, 0.55, kw)


def _cabinet(f):
    """4x12 dual-mic guitar cabinet: warm low-end thump, upper-mid bite, smooth roll-off above 4.8 kHz."""
    g = 1 / (1 + (f / 4700) ** 6) ** 0.5 * (f / 90) ** 2 / (1 + (f / 90) ** 2)
    return g * (0.76 + resonances(f, [(125, 0.55, 85), (420, 0.18, 280), (1450, 0.35, 900), (2850, 0.85, 1600)]))


def _guitar_lead(notes, variant=0, drive=8.5, bright=0.62, attack=0.005, release=0.11, glide=0.055, vibrato=1.0):
    rng = rng_for('elead', notes, variant)
    tabs_of = lambda f: (
        table(f, lambda h, fh: np.abs(np.sin(np.pi * h * 0.14)) / h ** 1.05 * np.exp(-fh / 1700), 9500, cache_key='gl_d'),
        table(f, lambda h, fh: (0.35 + abs(np.sin(np.pi * h * 0.11))) / h ** 0.72 * np.exp(-fh / 3900), 9500, cache_key='gl_l'),
    )
    sig, amp, _ = solo(notes, tabs_of, rng, attack=attack, release=release, glide=glide,
                       vib=(5.8, 0.011 * vibrato, 0.16), scoop=0.012, dip=0.14, swell=0.08, bright=bright)
    # Add crisp plectrum attack chirp on detached/accented notes before hitting the tube amp.
    for idx, item in enumerate(notes):
        a, _, _, v = item[:4]
        prev_end = notes[idx - 1][0] + notes[idx - 1][1] if idx else -9.0
        if a - prev_end >= 0.025 or (len(item) > 4 and '^' in item[4]):
            i = int(a * SR)
            k = min(len(sig) - i, int(0.035 * SR))
            if k > 8:
                sig[i:i + k] += banded(k, rng, [(1100, 4800, 0.28 * v, 140)], 0.0004, False)[0]
    driven = tube_saturate(sig, drive=drive, asym=0.24, sag=0.16) * np.clip(amp, 0, 1.4) ** 0.48
    return _ends(shape_with(driven, _cabinet, cache_key='cab_4x12'), 0.03)


@voice('sustain', 'E3', 'E6', ref='D4', ref_dur=0.8, phrase=_guitar_lead)
def lead_guitar(f, dur, vel=0.8, variant=0, **kw):
    """Tube-driven solo guitar with pitch bends, pick bite & 4x12 cab: defiance over a boss theme."""
    return _single(_guitar_lead, f, dur, vel, variant, 0.62, kw)


@voice('sustain', 'B0', 'E4', ref='E2', ref_dur=0.4)
def power_guitar(f, dur, mute=0.0, vel=0.8, variant=0, drive=13.0, fifth=True):
    """Double-tracked tube rhythm guitars. `mute` 1 = tight chunky palm-mute chug, 0 = wide open chord."""
    release = 0.05
    n = _n(dur + release)
    t = np.arange(n) / SR
    sides = []
    for side in range(2):
        rng = rng_for('power', round(f, 2), variant, side)
        x = np.zeros(n)
        for r, a in ((1, 1.0), (1.4983, 0.85), (2, 0.58)) if fifth else ((1, 1.0),):
            g = f * r * 2 ** (rng.normal(0, 3) / 1200)
            tab = table(g, lambda h, fh: np.abs(np.sin(np.pi * h * 0.11)) / h ** 0.78 * np.exp(-fh / 3400), 7500,
                        cache_key='pg_b')
            dull = table(g, lambda h, fh: 1 / h ** 1.3 * np.exp(-fh / 680), 7500, cache_key='pg_d')
            x += a * read((dull, tab), g * t + rng.random(), np.exp(-t / (0.045 if mute else 0.58)))
        fade = np.exp(-t * (13.5 * mute + 0.85)) * np.clip(t / 0.0018, 0, 1)
        pick = banded(n, rng, [(800, 3800, 0.36, 95)], stereo=False)[0]
        # Palm-mute adds an authentic woody low-end body thump around 130 Hz.
        thump = (mute * 0.25) * np.sin(2 * np.pi * min(160.0, f * 1.5) * t) * np.exp(-t * 28.0) if mute > 0.2 else 0.0
        y = tube_saturate((x + pick + thump) * fade * (0.62 + 0.48 * vel), drive=drive, asym=0.20, sag=0.12)
        sides.append(shape_with(y * np.clip((n / SR - t) / release, 0, 1) * np.exp(-t * 4.8 * mute),
                                _cabinet, cache_key='cab_4x12'))
    a, b = sides
    return _ends(np.stack([a + 0.12 * b, b + 0.12 * a]), 0.01)


@voice('sustain', 'C2', 'C8', ref_dur=0.4)
def chip(f, dur, duty=0.25, vel=0.8, variant=0, release=0.02, vibrato=0.0, decay=0.0):
    """Console pulse wave without the aliasing: retro games on purpose. `duty` 0.5, 0.25 or 0.125."""
    n = _n(dur + release)
    tc = ctl(n)
    tab = table(f, lambda h, fh: np.sin(np.pi * h * duty) / h, 16000, cache_key=('chip', round(duty, 3)))
    v = 0.006 * vibrato * ramp(tc, 0.18, 0.1) * np.sin(2 * np.pi * 6 * tc)
    return read((tab,), phase(f * (1 + v), n)) * up(ahr(tc, 0.002, dur, release) * np.exp(-decay * tc), n)


@voice('sustain', 'C1', 'C6', ref='D3', ref_dur=0.4)
def chip_tri(f, dur, vel=0.8, variant=0, release=0.015):
    """Console triangle wave: retro bass and soft leads."""
    n = _n(dur + release)
    tab = table(f, lambda h, fh: np.where(h % 2 == 1, np.where(h % 4 == 1, 1.0, -1.0) / h ** 2, 0.0), 16000,
                cache_key='chiptri')
    return read((tab,), f * np.arange(n) / SR) * up(ahr(ctl(n), 0.002, dur, release), n)

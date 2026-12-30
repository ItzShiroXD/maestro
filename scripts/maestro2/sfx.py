"""Sound effects for any game: ready recipes, seamless ambience beds, and the parts to build your own.

    from maestro2 import sfx
    sfx.slash(weight=0.7, variant=2)                       # stereo audio, trimmed, at a sensible level
    sfx.cast('ice'); sfx.impact('fire'); sfx.footstep('snow'); sfx.ui('confirm'); sfx.jingle('item')
    sfx.save_set('out/sfx', {'sword': sfx.slash, 'step_snow': (sfx.footstep, {'surface': 'snow'})}, variants=4)
    sfx.save_bed('out/ambience/cave.wav', 'cave', seconds=30)

Every recipe takes `variant` (0, 1, 2 ... are different takes of the same sound), `space` (a room from
mix.SPACES, or None for dry), `size` of that room and `level` in dB beside the default for its role.
Rules the finisher keeps: sound within a few milliseconds of the trigger, no click at either end, and a loudness
that suits the role, so a footstep never competes with an explosion.
"""
from __future__ import annotations

import functools
import inspect
from pathlib import Path

import numpy as np

from .core import banded, ctl, loudest, modal, phase, rng_for, shape_with, up, wander
from .dsp import SR, db, drift, fast_size, hp_gain, hz, lfo, lp_gain, lufs, midi, midi_hz, saturate, shaped_noise, spectral, sweep, true_peak

# role: (loudest 0.4 s in LUFS, highest true peak in dBTP). Louder means more important, not more exciting.
ROLES = {'ui': (-29, -8), 'step': (-31, -9), 'move': (-27, -6), 'pickup': (-25, -6), 'world': (-23, -4),
         'cast': (-20, -3), 'hit': (-19, -2), 'big': (-14, -1.5), 'jingle': (-18, -3)}
EFFECTS: dict[str, object] = {}


# ---------------------------------------------------------------------------------------- building blocks

def curve(n: int, points, power: float = 1.0) -> np.ndarray:
    """A shape through (position 0..1, level) points, eased between them. `power` > 1 makes it snappier."""
    x, y = zip(*points)
    u = np.arange(n) / max(n - 1, 1)
    k = np.clip(np.searchsorted(x, u, side='right') - 1, 0, len(x) - 2)
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = np.clip((u - x[k]) / np.maximum(x[k + 1] - x[k], 1e-9), 0, 1)
    s = s * s * (3 - 2 * s)
    return np.maximum(y[k] * (1 - s) + y[k + 1] * s, 0) ** power


def glide(n: int, points, partials=((1, 1.0),), rng=None, wobble: float = 0.0) -> np.ndarray:
    """A tone whose pitch moves through (position 0..1, Hz) points. `partials` = [(ratio, level), ...]. Mono."""
    x, y = zip(*points)
    tc = ctl(n)
    f = np.exp(np.interp(tc / max(tc[-1], 1e-9), x, np.log(y)))
    if wobble and rng is not None:
        f = f * 2 ** (wobble * wander(tc, 9.0, rng) / 12)
    ph = phase(f, n)
    out = np.zeros(n)
    for ratio, level in partials:
        if max(y) * ratio < 18000:
            out += level * np.sin(2 * np.pi * (ph * ratio + (rng.random() if rng is not None else 0)))
    return out


def noise(n: int, rng, stereo: bool = True) -> np.ndarray:
    return rng.standard_normal((2, n) if stereo else n)


def moving(n: int, rng, low, high, grain: float = 0.02) -> np.ndarray:
    """Stereo noise through a moving band: `low` and `high` in Hz, constant, (start, end) or one value per sample."""
    out = np.stack([sweep(rng.standard_normal(n), low, high, grain) for _ in range(2)])
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-9)


def scatter(n: int, rng, count: int, grain, when=None, loop: bool = False, width: float = 0.8) -> np.ndarray:
    """Many tiny sounds at random moments: crackle, debris, drips, sparkle. `grain(rng, u)` -> mono, u = 0..1 position.

    `when` maps a random 0..1 to a position, e.g. `lambda x: x ** 2` for most of them early.
    """
    out = np.zeros((2, n))
    for _ in range(int(count)):
        u = float(rng.random())
        u = u if when is None else float(when(u))
        g = grain(rng, u)
        at, k = int(u * n), len(g)
        a = (float(rng.uniform(-width, width)) + 1) * np.pi / 4
        idx = np.arange(at, at + k)
        if loop:
            idx %= n
        else:
            g, idx = g[:max(0, n - at)], idx[:max(0, n - at)]
        out[0, idx] += g * np.cos(a)
        out[1, idx] += g * np.sin(a)
    return out


def tick(rng, low=1500.0, high=7000.0, decay=(300, 1500), level=(0.1, 1.0)) -> np.ndarray:
    """One short ringing grain."""
    d = float(np.exp(rng.uniform(*np.log(decay))))
    f = float(np.exp(rng.uniform(np.log(low), np.log(high))))
    n = max(16, int(5.5 / d * SR))
    t = np.arange(n) / SR
    return rng.uniform(*level) ** 2 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * np.exp(-d * t) * np.clip(t * 4000, 0, 1)


def bubble(rng, low=300.0, high=1600.0) -> np.ndarray:
    """A bubble closing: a sine whose pitch rises as it dies."""
    f = float(np.exp(rng.uniform(np.log(low), np.log(high))))
    d = 0.13 * f ** 0.72
    n = int(min(0.25, 6 / d) * SR)
    t = np.arange(n) / SR
    return rng.uniform(0.2, 1) ** 1.5 * np.sin(2 * np.pi * f * (t + 0.5 * rng.uniform(2, 9) * t * t)) * np.exp(-d * t) * np.clip(t * 900, 0, 1)


def thump(n: int, rng, start: float, end: float, fall: float = 0.03, decay: float = 9.0) -> np.ndarray:
    """The low body of an impact: a pitch that drops and settles. Mono."""
    t = np.arange(n) / SR
    turns = 2 * np.pi * (end * t + (start - end) * fall * (1 - np.exp(-t / fall)))
    return np.sin(turns + rng.uniform(-0.2, 0.2)) * np.exp(-decay * t) * np.clip(t / 0.001, 0, 1)


def stack(n: int, *layers) -> np.ndarray:
    """Add layers: each is audio, or (audio, seconds, dB, pan)."""
    out = np.zeros((2, n))
    for layer in layers:
        x, at, level, pan = (tuple(layer) + (0.0, 0.0, 0.0))[:4] if isinstance(layer, tuple) else (layer, 0.0, 0.0, 0.0)
        x, i = np.atleast_2d(x), int(at * SR)
        k = min(x.shape[1], n - i)
        if k > 0:
            a = (pan + 1) * np.pi / 4
            out[0, i:i + k] += x[0, :k] * db(level) * np.cos(a) * 2 ** 0.5
            out[1, i:i + k] += x[-1, :k] * db(level) * np.sin(a) * 2 ** 0.5
    return out


def _s(seconds: float) -> int:
    return int(seconds * SR)


def _unit(x):
    return x / (np.abs(x).max() + 1e-9)


# ------------------------------------------------------------------------------------------- the finisher

def _causal_hp(f, cut):
    s = 1j * f / cut
    return s * s / (s * s + 1.4142 * s + 1)


def finish(x: np.ndarray, role: str = 'hit', space=None, size: float = 1.0, wet: float = 0.35, level: float = 0.0,
           tail: float = 0.03) -> np.ndarray:
    """Room, trimmed edges, no rumble, and the loudness of its role."""
    from .mix import limiter_gain, peak_curve, room
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    if space:
        ir = room(space, 11, size)
        m = fast_size(x.shape[1] + ir.shape[1])
        send = spectral(np.pad(x, ((0, 0), (0, m - x.shape[1]))), lambda f: hp_gain(f, 180, 1))
        far = np.fft.irfft(np.fft.rfft(send) * np.fft.rfft(ir, m), m)
        x = np.pad(x, ((0, 0), (0, m - x.shape[1]))) + far * wet
    # A causal high-pass (a zero-phase one would smear the attack backwards), and one shared low end.
    x = np.pad(x, ((0, 0), (_s(0.01), _s(0.25))))
    m, s = spectral(x[0] + x[1], lambda f: _causal_hp(f, 34)) / 2, spectral(x[0] - x[1], lambda f: _causal_hp(f, 34) * _causal_hp(f, 170)) / 2
    x = np.stack([m + s, m - s])
    loud = np.abs(x).max(axis=0)
    top = loud.max() + 1e-12
    over = np.nonzero(loud > top * db(-52))[0]
    a, b = max(0, over[0] - _s(0.0015)), min(x.shape[1], over[-1] + _s(0.02))
    x = x[:, a:b].copy()
    n = x.shape[1]
    k = min(_s(0.0012), n)
    x[:, :k] *= np.linspace(0, 1, k, endpoint=False)
    k = min(max(_s(tail), n // 8), n)
    x[:, -k:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, k + 1) / k)
    want, peak = ROLES[role]
    x *= db(want + level - loudest(x))
    # A very short sound cannot reach the loudness under its peak: shave up to 4 dB of peak, then accept it.
    over = true_peak(np.pad(x, ((0, 0), (0, 64)))) - (peak + min(level, 0.0))
    if over > 0:
        x *= db(-max(0.0, over - 4.0))
        y = np.pad(x, ((0, 0), (256, 256)))
        x = (y * limiter_gain(peak_curve(y), db(peak + min(level, 0.0) - 0.1), look=0.002, release=400.0))[:, 256:256 + n]
    return x.astype(np.float32)


def effect(role: str, space=None, wet: float = 0.35):
    """Turn a recipe `fn(rng, ...)` into an effect with `variant`, `space`, `size`, `level` and a finished result."""
    def wrap(fn):
        @functools.wraps(fn)
        def call(*args, variant: int = 0, space=space, size: float = 1.0, level: float = 0.0, raw: bool = False, **kw):
            named = {k: v for k, v in kw.items()}
            rng = rng_for('sfx', fn.__name__, args, sorted(named.items()), variant)
            x = fn(rng, *args, **kw)
            return x if raw else finish(x, role, space, size, wet, level)
        call.role = role
        EFFECTS[fn.__name__] = call
        return call
    return wrap


def settings(name: str) -> str:
    """What a recipe can be told, as text."""
    fn = EFFECTS[name]
    sig = inspect.signature(fn.__wrapped__)
    own = ', '.join(str(p) for k, p in sig.parameters.items() if k != 'rng')
    return f'{name}({own}) [{fn.role}] {(inspect.getdoc(fn) or "").splitlines()[0]}'


# ------------------------------------------------------------------------------------- materials, elements

# ring: modes (Hz, level, decay/s); noise: bands (low, high, level, decay/s); bits: debris (count, low, high, seconds)
MATERIALS = {
    'flesh': dict(ring=[], noise=[(120, 700, 1.0, 34), (700, 2600, 0.45, 60)], bits=None, low=(170, 62)),
    'slime': dict(ring=[], noise=[(200, 900, 0.8, 22), (900, 3200, 0.25, 40)], bits=None, low=(120, 70)),
    'wood': dict(ring=[(212, 1, 38), (433, .8, 48), (689, .5, 60), (1240, .35, 80), (1910, .2, 100)],
                 noise=[(300, 2500, 0.6, 70)], bits=(8, 700, 2600, 0.25), low=(150, 80)),
    'stone': dict(ring=[(840, .3, 110), (1370, .25, 130)], noise=[(180, 1400, 1.0, 40), (1400, 6000, 0.6, 70)],
                  bits=(26, 700, 4200, 0.45), low=(140, 52)),
    'metal': dict(ring=[(523, .7, 7), (1187, 1, 6), (1843, .8, 8), (2741, .7, 9), (3922, .55, 12), (5310, .4, 15), (7105, .25, 20)],
                  noise=[(1500, 9000, 0.8, 90)], bits=None, low=(170, 90)),
    'armor': dict(ring=[(318, .8, 22), (746, 1, 20), (1129, .7, 24), (1987, .5, 30), (3240, .35, 38)],
                  noise=[(600, 6000, 0.9, 60)], bits=(7, 1500, 5200, 0.22), low=(160, 70)),
    'glass': dict(ring=[(2210, .6, 16), (3370, .8, 14), (4890, .6, 18), (6730, .5, 22)], noise=[(3000, 14000, 0.9, 60)],
                  bits=(48, 2600, 10500, 0.7), low=None),
    'ice': dict(ring=[(1460, .7, 30), (2680, .7, 28), (4310, .5, 34), (6020, .35, 40)], noise=[(900, 5000, 0.7, 55), (5000, 13000, .5, 45)],
                bits=(34, 1800, 8800, 0.5), low=(190, 95)),
    'crystal': dict(ring=[(1318, .8, 6), (1981, .7, 6), (2639, .8, 7), (3960, .6, 9), (5285, .4, 12)], noise=[(3000, 11000, .4, 90)],
                    bits=(20, 2400, 9000, 0.6), low=None),
    'plant': dict(ring=[], noise=[(900, 5200, 1.0, 38), (250, 900, .35, 45)], bits=(22, 1400, 6200, 0.3), low=None),
}


def _strike(n, rng, material, vel=1.0, low_level=1.0):
    m = MATERIALS[material]
    out = banded(n, rng, [(a, b * (0.6 + 0.4 * vel), lv * 0.5, d) for a, b, lv, d in m['noise']])
    if m['ring']:
        shift = 2 ** (rng.normal(0, 0.8) / 12)
        out += 0.55 * modal(n, [(f * shift * 2 ** (rng.normal(0, 0.25) / 12), a * rng.uniform(.6, 1.2), d) for f, a, d in m['ring']], rng, 0.6)
    if m['low']:
        hi, lo = m['low']
        body = thump(n, rng, hi * rng.uniform(.93, 1.07), lo, 0.022, 17)
        out += low_level * 0.5 * (body + 0.35 * saturate(body, 3.0, 0.3))
    if m['bits']:
        count, a, b, secs = m['bits']
        k = min(n, _s(secs))
        out[:, :k] += 0.30 * scatter(k, rng, count, lambda r, u: tick(r, a, b, (120, 900)) * (1 - u), lambda x: 0.03 + 0.9 * x ** 1.6)
    return out


def _texture(kind: str, n: int, rng, env: np.ndarray, root: float = 440.0) -> np.ndarray:
    """What an element sounds like while it is there, shaped by `env`. Stereo."""
    secs = n / SR
    t = np.arange(n) / SR
    tc = ctl(n)
    if kind == 'fire':
        flutter = up(np.clip(1 + 0.55 * wander(tc, 26, rng) + 0.35 * wander(tc, 9, rng), 0.05, 3), n)
        x = moving(n, rng, 90, 260 + 1500 * env, 0.03) * flutter * 0.55
        x += scatter(n, rng, 60 * secs, lambda r, u: tick(r, 900, 6500, (350, 2500)) * 1.3, lambda v: v)
    elif kind == 'ice':
        x = 0.14 * moving(n, rng, 5000, 15000)
        x += scatter(n, rng, 75 * secs, lambda r, u: tick(r, 2300, 9500, (18, 90), (0.1, 0.55)), None) * 0.55
        x += 0.10 * modal(n, [(root * r, 0.7, 1.5) for r in (4, 5.98, 8.05, 11.9)], rng, 0.9)
    elif kind == 'lightning':
        gate = np.repeat(rng.random(n // 260 + 1) < 0.62, 260)[:n] * np.repeat(rng.uniform(0.3, 1, n // 700 + 1), 700)[:n]
        buzz = np.sign(np.sin(2 * np.pi * phase(np.full(len(tc), 57.0) * 2 ** (wander(tc, 14, rng) / 6), n))) * 0.5
        x = spectral((noise(n, rng) * 0.6 + buzz) * gate, lambda f: hp_gain(f, 700, 2) * lp_gain(f, 9500, 2))
        x += scatter(n, rng, 45 * secs, lambda r, u: r.standard_normal(90) * np.linspace(1, 0, 90) ** 2 * 1.2)
    elif kind == 'water':
        x = 0.35 * moving(n, rng, 250 + 500 * env, 1100 + 2600 * env, 0.03) * up(np.clip(1 + 0.5 * wander(tc, 14, rng), 0, 3), n)
        x += scatter(n, rng, 55 * secs, lambda r, u: bubble(r, 280, 2100) * 0.7)
    elif kind == 'wind':
        c = up(np.exp(np.log(700) + 0.5 * wander(tc, 5, rng)), n) * (0.7 + 0.9 * env)
        x = 0.7 * moving(n, rng, c * 0.6, c * 1.8, 0.03) + 0.18 * moving(n, rng, c * 3, c * 7)
    elif kind == 'earth':
        x = 0.7 * moving(n, rng, 40, 210, 0.05) * up(np.clip(1 + 0.6 * wander(tc, 18, rng), 0, 3), n)
        x += scatter(n, rng, 50 * secs, lambda r, u: tick(r, 170, 1900, (60, 300)) * 1.1)
    elif kind == 'light':
        shimmer = [modal(n, [(root * r * 2 ** (rng.normal(0, 4) / 1200), 1 / (1 + 0.35 * i), 0.8)], rng, 0.9)
                   * (1 + 0.35 * np.sin(2 * np.pi * rng.uniform(4, 9) * t + rng.uniform(0, 6)))
                   for i, r in enumerate((1, 1.5, 2, 2.25, 3, 4, 5, 6))]
        x = 0.28 * sum(shimmer) + 0.05 * moving(n, rng, 6000, 15000)
        x += scatter(n, rng, 22 * secs, lambda r, u: tick(r, 2600, 8800, (10, 40), (0.1, 0.5)), None) * 0.35
    elif kind == 'dark':
        low = root / 4
        x = sum(np.stack([np.sin(2 * np.pi * low * r * t * 2 ** (rng.normal(0, 14) / 1200) + rng.uniform(0, 6)) for _ in range(2)]) / (1 + i * .5)
                for i, r in enumerate((1, 1.06, 1.5, 2.12, 2.99, 4.24)))
        breath = shape_with(noise(n, rng), lambda f: sum(np.exp(-((f - c) / w) ** 2) for c, w in ((430, 90), (1150, 160), (2500, 300))))
        x = 0.30 * x + 0.22 * _unit(breath) * up(np.clip(1 + 0.8 * wander(tc, 7, rng), 0, 3), n)
    elif kind == 'poison':
        x = 0.25 * moving(n, rng, 300, 1500) + scatter(n, rng, 70 * secs, lambda r, u: bubble(r, 160, 900) * 0.9)
    elif kind == 'arcane':
        ratio = rng.choice([1.41, 2.76, 3.51])
        ph = phase(root * 2 ** (0.03 * wander(tc, 6, rng)), n)
        fm = [np.sin(2 * np.pi * ph * d + (0.5 + 2.6 * env) * np.sin(2 * np.pi * ph * ratio * d)) for d in (1.0, 1.004)]
        x = 0.34 * np.stack(fm) + 0.10 * moving(n, rng, 2000 + 4000 * env, 6000 + 8000 * env)
        x += scatter(n, rng, 18 * secs, lambda r, u: tick(r, 1800, 7400, (14, 60), (0.1, 0.5))) * 0.4
    else:
        raise ValueError(f'no element {kind!r}: fire ice lightning water wind earth light dark poison arcane')
    return x * env


ELEMENTS = ('fire', 'ice', 'lightning', 'water', 'wind', 'earth', 'light', 'dark', 'poison', 'arcane')


# ------------------------------------------------------------------------------------------------- combat

def _swoosh(n, rng, weight, peak=0.42):
    env = curve(n, [(0, 0), (peak * 0.55, 0.22), (peak, 1), (peak + 0.22, 0.34), (1, 0)], 1.5)
    centre = (2700 - 2050 * weight) * rng.uniform(0.9, 1.1) * (0.5 + 0.95 * env)
    x = moving(n, rng, centre * 0.55, centre * 1.75, 0.014) * env
    x += 0.35 * moving(n, rng, centre * 0.18, centre * 0.5, 0.03) * env ** 0.8
    turn = np.linspace(-0.55, 0.55, n) * rng.choice([-1, 1])
    return np.stack([x[0] * np.cos((turn + 1) * np.pi / 4), x[1] * np.sin((turn + 1) * np.pi / 4)]) * 1.4


@effect('move')
def whoosh(rng, weight=0.4, dur=None):
    """Something passing fast through air: dodges, swings, thrown things. `weight` 0 a dagger .. 1 a giant hammer."""
    return _swoosh(_s(dur or 0.17 + 0.38 * weight), rng, weight)


@effect('hit')
def slash(rng, weight=0.5, metal=0.6):
    """A blade cutting: air, edge and a thin ring of steel. `metal` 0 = claw or wind, 1 = long bright sword."""
    n = _s(0.26 + 0.30 * weight)
    x = _swoosh(n, rng, 0.25 + 0.5 * weight, 0.15)
    env = curve(n, [(0, 0), (0.06, 0.5), (0.15, 1), (0.36, 0.28), (1, 0)], 1.6)
    centre = (5200 - 1800 * weight) * (0.75 + 0.6 * env)
    x += 0.55 * moving(n, rng, centre * 0.8, centre * 1.9, 0.01) * env ** 1.4
    if metal:
        base = 1650 * 2 ** (rng.uniform(-3, 3) / 12) * (1.25 - 0.5 * weight)
        ring = modal(n, [(base * r * 2 ** (rng.normal(0, 0.3) / 12), a, 9 + 3 * i) for i, (r, a) in
                         enumerate(((1, .5), (1.52, .8), (2.31, 1), (3.18, .8), (4.27, .5)))], rng, 0.7)
        rise = curve(n, [(0, 0), (0.07, 0.2), (0.15, 1), (1, 1)])
        x += metal * 0.35 * ring * rise
    return x


@effect('hit')
def hit(rng, material='flesh', weight=0.5):
    """An impact on a material: flesh slime wood stone metal armor glass ice crystal plant."""
    n = _s(0.5 + 0.7 * weight)
    x = _strike(n, rng, material, 0.6 + 0.6 * weight, 0.4 + 0.9 * weight)
    x += 0.5 * banded(n, rng, [(1800, 9000, 0.6, 420)])                      # the instant of contact
    if weight > 0.55:
        x += (weight - 0.4) * 0.8 * thump(n, rng, 130, 48, 0.045, 8)
    if material == 'slime':
        x += scatter(n, rng, 14, lambda r, u: bubble(r, 200, 900), lambda v: 0.02 + 0.35 * v)
    return saturate(x / (np.abs(x).max() + 1e-9), 1.0 + 1.2 * weight)


@effect('hit', space='room', wet=0.25)
def clash(rng, weight=0.5):
    """Steel on steel: a parry, a block, crossed swords. Bright strike and a long ring."""
    n = _s(1.5)
    base = (880 - 330 * weight) * 2 ** (rng.uniform(-1.5, 1.5) / 12)
    ratios = (1, 1.51, 2.13, 2.76, 3.42, 4.27, 5.4, 6.8, 8.1)
    modes = [(base * r * d, (0.5 + 0.6 * np.exp(-((r - 3) / 2.2) ** 2)) * rng.uniform(.7, 1.2), (3.2 + 0.9 * i) * rng.uniform(.8, 1.2))
             for i, r in enumerate(ratios) for d in (1.0, 1.006)]
    x = 0.5 * modal(n, modes, rng, 0.7) + banded(n, rng, [(2500, 14000, 0.9, 95), (600, 2500, 0.6, 70)])
    scrape = curve(n, [(0, 0), (0.01, 1), (0.10, 0.25), (0.2, 0), (1, 0)])
    return x + 0.25 * moving(n, rng, 3500, 11000, 0.01) * scrape + 0.35 * weight * thump(n, rng, 210, 95, 0.02, 20)


@effect('hit')
def shield_block(rng, material='wood', weight=0.6):
    """A blow stopped by a shield or guard: dull, heavy, and clearly not a hit."""
    n = _s(0.5)
    x = _strike(n, rng, material, 0.4, 1.0) * 0.7 + 0.6 * _strike(n, rng, 'armor', 0.3, 0.3)
    return spectral(x + weight * thump(n, rng, 190, 72, 0.03, 15), lambda f: lp_gain(f, 4200, 1))


@effect('big', space='open', wet=0.4)
def explosion(rng, scale=0.6):
    """A blast: crack, fireball and rolling debris. `scale` 0.2 a firecracker .. 1 a castle."""
    n = _s(0.9 + 2.2 * scale)
    t = np.arange(n) / SR
    decay = 5.5 - 3.6 * scale
    top = 500 + 7000 * np.exp(-t / (0.10 + 0.22 * scale))
    x = 1.0 * moving(n, rng, 45, top, 0.03) * np.exp(-decay * t) * np.clip(t / 0.002, 0, 1)
    x += 1.5 * thump(n, rng, 150 - 50 * scale, 47 - 14 * scale, 0.10, decay * 0.9)
    x += banded(n, rng, [(1200, 12000, 1.4, 60)])
    x += 0.45 * scatter(n, rng, 30 + 90 * scale, lambda r, u: tick(r, 250, 3200, (40, 350)) * (1.1 - u), lambda v: 0.05 + 0.8 * v ** 1.3)
    rumble = moving(n, rng, 35, 160, 0.06) * up(np.clip(1 + 0.7 * wander(ctl(n), 9, rng), 0, 3), n)
    return saturate(0.5 * (x + 0.7 * rumble * np.exp(-decay * 0.6 * t) * np.clip(t / 0.08, 0, 1)), 2.0)


@effect('hit')
def shot(rng, kind='laser'):
    """A projectile leaving: 'laser', 'bow', 'cannon', 'bullet' or 'orb'."""
    if kind == 'bow':
        n = _s(0.5)
        string = modal(n, [(142 * r, 1 / r, 20 + 6 * r) for r in (1, 2, 3, 4.1)], rng, 0.2)
        return stack(n, 0.8 * string, (_swoosh(_s(0.24), rng, 0.1, 0.2), 0.012, -3), banded(n, rng, [(900, 6000, 0.35, 160)]))
    if kind == 'cannon':
        n = _s(1.3)
        t = np.arange(n) / SR
        return saturate(moving(n, rng, 60, 300 + 5000 * np.exp(-t / 0.05), 0.02) * np.exp(-6 * t) + 1.4 * thump(n, rng, 170, 48, 0.06, 6), 2.0)
    if kind == 'bullet':
        n = _s(0.45)
        return saturate(banded(n, rng, [(500, 12000, 1.5, 55), (120, 900, 1.2, 28)]) + thump(n, rng, 220, 70, 0.02, 24), 2.4)
    if kind == 'orb':
        n = _s(0.45)
        env = curve(n, [(0, 0), (0.05, 1), (0.4, 0.4), (1, 0)], 1.3)
        return np.stack([glide(n, [(0, 320), (0.15, 760), (1, 300)], ((1, 1), (2.01, .35), (3.02, .12)), rng, 0.3) * env for _ in range(2)]) \
            + 0.35 * moving(n, rng, 600, 3000) * env
    n = _s(0.34)
    env = curve(n, [(0, 0), (0.01, 1), (0.35, 0.45), (1, 0)], 1.4)
    f = 2300 * 2 ** (rng.uniform(-2, 2) / 12)
    return np.stack([glide(n, [(0, f), (0.3, f * 0.36), (1, f * 0.12)], ((1, 1), (2, .5), (3, .3), (4, .15)), rng) * env for _ in range(2)]) \
        + 0.4 * moving(n, rng, (3000, 500), (9000, 2000)) * env ** 2


# -------------------------------------------------------------------------------------------------- magic

@effect('cast', space='hall', wet=0.3)
def cast(rng, element='arcane', weight=0.4, root='D5'):
    """A spell leaving the hand: a pulse of tone, a rush of air and the element trailing off."""
    n = _s(0.55 + 0.55 * weight)
    env = curve(n, [(0, 0), (0.06, 1), (0.25, 0.62), (0.6, 0.2), (1, 0)], 1.2)
    f = hz(root) * (1.0 - 0.45 * weight) * 2 ** (rng.uniform(-0.3, 0.3) / 12)
    dark = element in ('dark', 'earth', 'poison', 'fire')
    path = [(0, f * 0.5), (0.10, f), (1, f * (0.75 if dark else 1.12))]
    pulse = np.stack([glide(n, path, ((1, 1), (1.5, .4), (2.003, .45), (3.01, .2)), rng, 0.12) for _ in range(2)])
    x = 1.0 * _texture(element, n, rng, env, f) + 0.30 * pulse * env * (0.5 if dark else 1.0)
    k = _s(0.22 + 0.2 * weight)
    return stack(n, x, (_swoosh(k, rng, 0.25 + 0.6 * weight, 0.25), 0.0, -4), (thump(_s(0.3), rng, 190, 80, 0.03, 16), 0.0, -8 + 8 * weight))


@effect('cast', space='hall', wet=0.25)
def charge(rng, element='arcane', dur=1.2, root='D4'):
    """Power gathering, rising to the moment of release. Cut it or play `cast` when the player lets go."""
    n = _s(dur)
    env = curve(n, [(0, 0.05), (0.6, 0.45), (0.96, 1), (1, 0.85)], 1.2)
    f = hz(root)
    u = np.arange(n) / n
    throb = 0.72 + 0.28 * np.sin(2 * np.pi * (4 * u * dur + 7 * u ** 3 * dur))
    tone = np.stack([glide(n, [(0, f), (0.7, f * 1.5), (1, f * 2.0)], ((1, 1), (2.004, .5), (3.0, .3), (4.02, .2)), rng, 0.06) for _ in range(2)])
    air = moving(n, rng, 300 + 2600 * env, 1200 + 9000 * env, 0.03)
    return _texture(element, n, rng, env, f * 2) + (0.36 * tone * throb + 0.22 * air) * env


@effect('hit', space='hall', wet=0.25)
def impact(rng, element='arcane', weight=0.6, root='D4'):
    """A spell landing: a body, a burst and what the element leaves behind."""
    n = _s(0.7 + 0.8 * weight)
    env = curve(n, [(0, 0), (0.008, 1), (0.16, 0.5), (0.5, 0.14), (1, 0)], 1.2)
    solid = {'ice': 'ice', 'earth': 'stone', 'light': 'crystal', 'lightning': 'metal'}.get(element)
    x = 1.15 * _texture(element, n, rng, env, hz(root) * 2)
    x += (0.35 + 0.5 * weight) * (1.5 if element in ('earth', 'dark', 'fire') else 1.0) * thump(n, rng, 170, 52, 0.045, 11 - 5 * weight) + banded(n, rng, [(700, 9000, 0.6, 60)])
    if solid:
        x += 0.6 * _strike(n, rng, solid, 0.8, 0.2)
    return saturate(0.6 * x, 1.2 + 0.8 * weight)


def _chimes(n, rng, notes, step, decay, level=0.5, partials=((1, 1.0), (2.0, .30), (3.01, .12), (5.4, .05)), at=0.0):
    out = np.zeros((2, n))
    for i, note in enumerate(notes):
        f, k = hz(note) if isinstance(note, str) else midi_hz(note), int((at + i * step) * SR)
        if k < n:
            out[:, k:] += level * modal(n - k, [(f * r, a, decay * (0.7 + 0.5 * r)) for r, a in partials], rng, 0.5, 0.003)
    return out


@effect('cast', space='hall', wet=0.45)
def heal(rng, root='D5'):
    """Recovery: a warm rising chord with sparkle. In the root's major key so it can match the music."""
    n, r = _s(1.6), midi(root)
    env = curve(n, [(0, 0), (0.2, 0.8), (0.5, 1), (1, 0)])
    warm = np.stack([sum(glide(n, [(0, midi_hz(r + k - 12)), (1, midi_hz(r + k - 12))], ((1, 1), (2, .3)), rng, 0.05) for k in (0, 4, 7, 14))
                     for _ in range(2)])
    return 0.12 * warm * env + 0.5 * _texture('light', n, rng, env * 0.7, midi_hz(r)) + _chimes(n, rng, [r + k for k in (0, 4, 7, 12, 16)], 0.085, 3.0, 0.4)


@effect('cast', space='hall', wet=0.35)
def buff(rng, root='D4', down=False):
    """A status change: rising for a boon, falling (`down=True`) for a curse."""
    n, f = _s(0.95), hz(root)
    env = curve(n, [(0, 0), (0.12, 0.8), (0.5, 1), (1, 0)], 1.2)
    ends = ((0, f), (0.45, f * 1.5), (1, f * 2)) if not down else ((0, f * 1.41), (0.4, f), (1, f * 0.6))
    x = np.stack([glide(n, ends, ((1, 1), (1.5, .5 if not down else .1), (2.004, .5), (3.01, .25)), rng, 0.1) for _ in range(2)])
    return 0.5 * x * env + 0.5 * _texture('light' if not down else 'dark', n, rng, env, f * 2)


@effect('cast', space='hall', wet=0.4)
def teleport(rng, arrive=False):
    """Vanishing (air drawn in, then gone) or, with `arrive=True`, appearing."""
    n = _s(0.7)
    pts = [(0, 0), (0.55, 0.5), (0.72, 1), (0.78, 0.15), (1, 0)]
    env = curve(n, pts, 1.3)
    x = 0.7 * moving(n, rng, 400 + 3000 * env, 1500 + 9000 * env, 0.015) * env
    x += 0.4 * np.stack([glide(n, [(0, 260), (0.72, 1500), (1, 1800)], ((1, 1), (1.5, .4), (2.01, .4)), rng, 0.2) for _ in range(2)]) * env
    if arrive:
        x = x[:, ::-1]
    at = 0.0 if arrive else 0.50
    return stack(_s(0.95), x, (thump(_s(0.4), rng, 230, 90, 0.03, 13), at, -4), (_chimes(_s(0.5), rng, ['A6', 'E7'], 0.03, 9, 0.3), at, -4))


# ------------------------------------------------------------------------------------------------ movement

SURFACES = {   # bands (low, high, level, decay/s) for one touch, grains (count, low, high, seconds), body Hz
    'stone': ([(250, 1800, .8, 95), (1800, 7000, .5, 160)], (4, 1500, 5500, .05), 95),
    'wood': ([(160, 900, 1.0, 60), (900, 3500, .4, 120)], None, 120),
    'grass': ([(700, 3200, .6, 45), (3200, 9500, .5, 50)], (16, 1800, 7500, .10), 80),
    'dirt': ([(180, 1300, 1.0, 55), (1300, 4500, .35, 80)], (10, 700, 3600, .08), 85),
    'sand': ([(600, 2600, .7, 34), (2600, 9000, .6, 36)], (26, 2200, 8000, .13), 75),
    'snow': ([(500, 2100, .7, 30), (2100, 6500, .4, 34)], (60, 900, 4600, .16), 78),
    'metal': ([(400, 3000, .6, 90), (3000, 9000, .4, 130)], None, 130),
    'water': ([(350, 1800, .8, 26), (1800, 7000, .5, 32)], None, 90),
    'leaves': ([(1200, 5200, .8, 32), (5200, 12000, .5, 40)], (34, 2200, 9500, .15), 70),
}


def _touch(n, rng, surface, strength):
    bands, grains, body = SURFACES[surface]
    slow = 0.007 if surface in ('snow', 'sand', 'grass', 'leaves', 'water') else 0.0015
    x = banded(n, rng, [(a, b, lv, d * rng.uniform(.85, 1.15)) for a, b, lv, d in bands], slow)
    x += 0.8 * strength * thump(n, rng, body * 1.7, body * rng.uniform(.93, 1.07), 0.012, 42)
    if grains:
        count, a, b, secs = grains
        k = min(n, _s(secs * 1.3))
        x[:, :k] += 0.5 * scatter(k, rng, count, lambda r, u: tick(r, a, b, (250, 1600)), lambda v: v ** 1.2 * 0.9, width=0.4)
    if surface == 'metal':
        x += 0.35 * modal(n, [(390 * rng.uniform(.96, 1.04), 1, 16), (927, .7, 20), (1610, .5, 26), (2480, .3, 34)], rng, 0.3)
    if surface == 'water':
        x += 0.8 * scatter(n, rng, 9, lambda r, u: bubble(r, 380, 1900), lambda v: 0.05 + 0.6 * v, width=0.4)
    return x * strength


@effect('step')
def footstep(rng, surface='stone', weight=0.5):
    """One step, heel then toe: stone wood grass dirt sand snow metal water leaves. Use four or more variants."""
    n = _s(0.32)
    gap = rng.uniform(0.045, 0.075)
    return stack(n, _touch(n, rng, surface, 0.8 + 0.5 * weight), (_touch(n, rng, surface, 0.5), gap, -3 + rng.normal(0, 1)))


@effect('move')
def jump(rng, weight=0.3, surface='stone', cute=0.0):
    """Leaving the ground: a push and a lift of air. `cute` adds a rising blip for arcade games."""
    n = _s(0.30)
    x = stack(n, (_touch(n, rng, surface, 0.7), 0, -4), (_swoosh(_s(0.24), rng, 0.2 + 0.5 * weight, 0.35), 0.01, 0))
    if cute:
        env = curve(n, [(0, 0), (0.05, 1), (0.6, 0.6), (1, 0)])
        x += cute * 0.6 * np.stack([glide(n, [(0, 280), (0.6, 620), (1, 700)], ((1, 1), (3, .12))) * env] * 2)
    return x


@effect('move')
def land(rng, surface='stone', weight=0.5):
    """Coming down: both feet, the body's weight and what the ground does."""
    n = _s(0.5)
    x = stack(n, _touch(n, rng, surface, 1.1 + 0.5 * weight), (_touch(n, rng, surface, 0.8), 0.018, -2))
    return x + (0.5 + weight) * thump(n, rng, 130, 58 - 14 * weight, 0.03, 16 - 7 * weight)


@effect('move')
def dash(rng, element='wind', dur=0.32):
    """A burst of speed with a trace of an element."""
    n = _s(dur)
    env = curve(n, [(0, 0), (0.08, 1), (0.4, 0.5), (1, 0)], 1.2)
    return _swoosh(n, rng, 0.45, 0.18) + 0.5 * _texture(element, n, rng, env, 660.0) + 0.5 * thump(n, rng, 160, 70, 0.02, 24)


# --------------------------------------------------------------------------------------------- the world

@effect('world', space='room', wet=0.3)
def door(rng, material='wood', closing=False):
    """A door: latch, creak or scrape, and a heavy stop."""
    n = _s(1.5)
    k = _s(0.95)
    env = curve(k, [(0, 0), (0.15, 0.7), (0.6, 1), (1, 0)])
    if material == 'wood':       # stick and slip: a slow pulse train through the panel
        rate = 34 + 40 * curve(k, [(0, 0.2), (0.5, 1), (1, 0.4)]) + 6 * up(wander(ctl(k), 6, rng), k)
        ph = np.cumsum(rate) / SR
        pulses = np.diff(np.floor(ph), prepend=0.0) * (1 + 0.4 * rng.standard_normal(k))
        drag = shape_with(pulses, lambda f: sum(a / np.sqrt(1 + ((f - c) / 60) ** 2) for c, a in ((430, 1), (870, .8), (1420, .6), (2300, .35))))
        drag = np.stack([drag, drag]) / (np.abs(drag).max() + 1e-9) * 0.5
    else:
        drag = 0.5 * moving(k, rng, 90, 900 if material == 'stone' else 2600, 0.03) * up(np.clip(1 + 0.6 * wander(ctl(k), 22, rng), 0, 3), k)
        if material == 'metal':
            drag += 0.10 * modal(k, [(f, 1, 1.5) for f in (411, 1033, 1790, 2611)], rng, 0.5)
    latch = _strike(_s(0.3), rng, 'metal' if material != 'stone' else 'stone', 0.4, 0.1)
    stop = _strike(_s(0.6), rng, material if material in MATERIALS else 'stone', 0.6, 1.4) + 0.9 * thump(_s(0.6), rng, 110, 46, 0.03, 11)
    if closing:
        return stack(n, (drag * env, 0.0, -6), (stop, 0.86, 0), (latch, 0.98, -10))
    return stack(n, (latch, 0.0, -8), (drag * env, 0.12, -3), (stop, 1.0, -9))


@effect('world')
def lever(rng, material='metal'):
    """A switch thrown: ratchet clicks and a solid stop."""
    n = _s(0.6)
    clicks = [(_strike(_s(0.08), rng, 'wood', 0.5, 0.2), 0.05 + 0.045 * i, -9 + i) for i in range(3)]
    return stack(n, *clicks, (_strike(_s(0.4), rng, material, 0.5, 1.2), 0.20, 0), (thump(_s(0.3), rng, 150, 70, 0.02, 18), 0.20, -3))


@effect('world')
def chest(rng, root='D5'):
    """A chest opening: catch, lid, and a first glint of what is inside. Follow with jingle('item')."""
    n = _s(1.1)
    creak = _unit(door.__wrapped__(rng, 'wood')[:, _s(0.12):_s(0.62)])
    k = creak.shape[1]
    r = midi(root)
    return stack(n, (_strike(_s(0.25), rng, 'metal', 0.5, 0.3), 0, -8), (creak * curve(k, [(0, 0), (0.2, 1), (1, 0)]), 0.06, -7),
                 (_strike(_s(0.4), rng, 'wood', 0.6, 1.2), 0.44, -2), (_chimes(_s(0.65), rng, [r + 7, r + 12, r + 19], 0.05, 5, 0.4), 0.42, -4))


@effect('world')
def splash(rng, weight=0.5):
    """A body entering water: slap, spray and bubbles closing."""
    n = _s(0.7 + 0.8 * weight)
    t = np.arange(n) / SR
    x = banded(n, rng, [(200, 1400, 1.0, 14 - 6 * weight), (1400, 6000, .8, 11), (6000, 14000, .3, 9)], 0.006)
    x += (0.5 + 0.7 * weight) * thump(n, rng, 170, 62, 0.04, 11)
    x += 0.9 * scatter(n, rng, 26 + 50 * weight, lambda r, u: bubble(r, 220, 1500), lambda v: 0.08 + 0.75 * v ** 1.3)
    return x + 0.12 * moving(n, rng, 2500, 9000) * np.exp(-3.5 * t) * np.clip((t - 0.05) / 0.1, 0, 1)


@effect('world')
def shatter(rng, material='glass', weight=0.5):
    """Something breaking for good: the crack, then a fall of pieces. glass ice crystal stone wood."""
    n = _s(0.9 + 0.8 * weight)
    x = _strike(n, rng, material, 1.0, 0.5 + weight)
    low, high = {'glass': (2400, 10500), 'ice': (1500, 8000), 'crystal': (1900, 9500), 'stone': (220, 2400), 'wood': (300, 2400)}[material]
    ring = {'glass': (14, 60), 'ice': (30, 130), 'crystal': (9, 40), 'stone': (70, 300), 'wood': (60, 250)}[material]
    x += scatter(n, rng, 70 + 110 * weight, lambda r, u: tick(r, low, high, ring) * (1.05 - u) * 0.8, lambda v: 0.01 + 0.85 * v ** 1.8)
    return x + 0.8 * banded(n, rng, [(low * 0.8, high * 1.2, 0.8, 30)])


@effect('world')
def crack(rng, material='ice'):
    """A warning: ice, stone or wood starting to give way."""
    n = _s(0.7)
    spots = np.sort(rng.uniform(0, 0.42, 5))
    parts = [(_strike(_s(0.22), rng, material, 0.9, 0.5), at, -3 - 6 * rng.random(), rng.uniform(-.5, .5)) for at in np.r_[0, spots]]
    zing = 0
    if material == 'ice':        # long cracks sing downwards: high tones travel faster through the sheet
        zing = 0.5 * np.stack([glide(n, [(0, 5200), (0.12, 1500), (1, 420)], ((1, 1), (1.5, .4)), rng, 0.2)] * 2) * curve(n, [(0, 0), (.01, 1), (.25, .25), (1, 0)], 1.4)
    return stack(n, *parts) + zing


@effect('big', space='open', wet=0.35)
def thunder(rng, near=0.6):
    """Lightning's sound: a tearing crack when `near`, a long roll when far."""
    n = _s(4.5)
    t = np.arange(n) / SR
    roll = moving(n, rng, 30, 130 + 500 * near * np.exp(-t / 0.7), 0.06) * up(np.clip(0.8 + 0.9 * wander(ctl(n), 5, rng), 0, 4), n)
    roll *= np.exp(-1.0 * t) * np.clip(t / (0.02 + 0.4 * (1 - near)), 0, 1)
    k = _s(0.6)
    tear = _texture('lightning', k, rng, curve(k, [(0, 0), (0.02, 1), (0.3, 0.6), (1, 0)], 1.3))
    return stack(n, roll, (tear, 0.0, 20 * near - 14), (thump(n, rng, 95, 36, 0.15, 2.6), 0.05, -3))


@effect('world', space='room', wet=0.3)
def machine(rng, kind='gate', dur=1.6):
    """Moving machinery: 'gate' chains and a stop, 'gears' turning, 'lift' hum with a clunk."""
    n = _s(dur + 0.6)
    k = _s(dur)
    env = curve(k, [(0, 0), (0.08, 1), (0.94, 1), (1, 0)])
    if kind == 'lift':
        hum = np.stack([glide(k, [(0, 48), (0.15, 72), (0.9, 72), (1, 50)], ((1, 1), (2, .7), (3, .4), (5, .2)), rng, 0.05) for _ in range(2)])
        body = 0.35 * hum * env + 0.10 * moving(k, rng, 400, 2200) * env
    else:
        step = 0.085 if kind == 'gate' else 0.14
        hits = [(_strike(_s(0.2), rng, 'armor' if kind == 'gate' else 'wood', 0.5, 0.3), i * step + rng.uniform(0, 0.012), -6 - 5 * rng.random(), rng.uniform(-.3, .3))
                for i in range(int(dur / step))]
        body = stack(k, *hits) + 0.22 * moving(k, rng, 90, 700, 0.03) * env
    return stack(n, body, (_strike(_s(0.6), rng, 'armor', 0.6, 1.5) + thump(_s(0.6), rng, 120, 48, 0.03, 9), dur, 0))


# ------------------------------------------------------------------------------------ interface and rewards

@effect('ui')
def ui(rng, kind='confirm', root='D5', soft=0.6):
    """Menus: move confirm cancel error open close tick equip buy save. `root` tunes the set to the game's key."""
    r = midi(root)
    p = ((1, 1.0), (2.0, .35 * (1.4 - soft)), (3.0, .18 * (1.4 - soft)), (4.2, .10 * (1.3 - soft)))
    click = [(1800, 8000, 0.28 * (1.3 - soft), 420)]

    def pling(notes, step, decay, secs, touch=1.0):
        n = _s(secs)
        return _chimes(n, rng, [r + k for k in notes], step, decay, 0.6, p) + touch * banded(n, rng, click)
    if kind == 'move':
        return pling([12], 0, 34, 0.12, 0.7)
    if kind == 'tick':
        return pling([24], 0, 90, 0.05, 1.0)
    if kind == 'confirm':
        return pling([7, 12], 0.06, 11, 0.45)
    if kind == 'cancel':
        return pling([5, 0], 0.06, 16, 0.32, 0.6)
    if kind == 'error':
        n = _s(0.28)
        return stack(n, *[(_chimes(_s(0.13), rng, [r - 12, r - 11], 0, 24, 0.6, ((1, 1), (2, .5), (3, .4))), at, 0) for at in (0, 0.11)])
    if kind in ('open', 'close'):
        n = _s(0.34)
        env = curve(n, [(0, 0), (0.3, 1), (1, 0)], 1.3)
        notes = [0, 7, 14] if kind == 'open' else [14, 7, 0]
        lift = (900, 3200) if kind == 'open' else (3200, 900)
        return _chimes(n, rng, [r + k for k in notes], 0.035, 14, 0.4, p) + 0.10 * moving(n, rng, tuple(x * .6 for x in lift), tuple(x * 1.8 for x in lift)) * env
    if kind == 'equip':
        return stack(_s(0.4), (_strike(_s(0.2), rng, 'armor', 0.4, 0.4), 0, -7), (_chimes(_s(0.35), rng, [r, r + 7], 0.04, 13, 0.6, p), 0.03, 0))
    if kind == 'buy':
        return stack(_s(0.5), *[(_chimes(_s(0.4), rng, [r + k], 0, 13, 0.5, ((1, 1), (2.76, .6), (5.4, .3))), at, 0) for k, at in ((19, 0), (24, .055), (24, .12))])
    if kind == 'save':
        return pling([0, 4, 7, 12], 0.075, 5, 0.95, 0.4)
    raise ValueError(f'no ui sound {kind!r}: move tick confirm cancel error open close equip buy save')


@effect('pickup')
def pickup(rng, kind='coin', step=0, root='D5'):
    """Collecting: coin gem orb heart key ammo. Raise `step` for each one in a row and the run climbs a scale."""
    r = midi(root) + 12 * (step // 5) + (0, 2, 4, 7, 9)[step % 5]
    if kind == 'coin':
        return _chimes(_s(0.45), rng, [r + 7, r + 12], 0.06, 10, 0.5, ((1, 1), (2.76, .5), (5.40, .25), (8.9, .1)))
    if kind == 'gem':
        return _chimes(_s(0.7), rng, [r + 12, r + 16, r + 19], 0.035, 7, 0.5, ((1, 1), (2.01, .4), (4.1, .2)))
    if kind == 'heart':
        n = _s(0.8)
        return _chimes(n, rng, [r, r + 4, r + 7], 0.07, 5, 0.6, ((1, 1), (2, .25))) + 0.15 * _texture('light', n, rng, curve(n, [(0, 0), (.3, 1), (1, 0)]), midi_hz(r))
    if kind == 'key':
        return stack(_s(0.6), (_strike(_s(0.25), rng, 'metal', 0.4, 0.0), 0, -6), (_strike(_s(0.25), rng, 'metal', 0.4, 0.0), .07, -9),
                     (_chimes(_s(0.5), rng, [r + 7, r + 12], .08, 7, .5), .06, 0))
    if kind == 'ammo':
        return stack(_s(0.3), (_strike(_s(0.2), rng, 'armor', 0.5, 0.4), 0, 0), (_strike(_s(0.15), rng, 'metal', 0.4, 0.0), 0.06, -8))
    n = _s(0.40)              # orb: a soft drop upwards
    env = curve(n, [(0, 0), (0.06, 1), (0.4, 0.4), (1, 0)], 1.2)
    f = midi_hz(r)
    return 0.6 * np.stack([glide(n, [(0, f * 0.7), (0.15, f), (1, f)], ((1, 1), (2, .3), (3.01, .1))) * env] * 2) + 0.3 * _chimes(n, rng, [r + 12], 0, 12)


# (voice, scale semitones above the root, start beat, beats, level) - original phrases, moved to any key by `root`
JINGLES = {
    'item': (150, [('celesta', [(0, 0, .5), (4, .5, .5), (9, 1, .5), (14, 1.5, .5), (12, 2, 3)], 0), ('harp', [(-12, 0, 2), (-5, .5, 2), (-3, 1, 2), (0, 2, 3), (4, 2.1, 3), (7, 2.2, 3)], -4),
                   ('strings', [(0, 2, 2.4), (4, 2, 2.4), (7, 2, 2.4)], -7)]),
    'ability': (112, [('horn', [(-12, 0, 1), (-5, 1, .75), (-3, 1.75, .25), (0, 2, 3.5)], -3), ('strings', [(0, 2, 3.4), (4, 2, 3.4), (7, 2, 3.4), (12, 2, 3.4)], -4),
                      ('harp', [(0, 0, 1), (7, .5, 1), (12, 1, 1), (14, 1.5, 1), (16, 2, 2), (19, 2.25, 2), (24, 2.5, 3)], -2), ('timpani', [(-24, 0, 1), (-24, 2, 3)], -5), ('cymbal', [(None, 2, 3)], -12)]),
    'secret': (132, [('celesta', [(0, 0, .5), (3, .5, .5), (2, 1, .5), (8, 1.5, .5), (7, 2, 2.5)], 0), ('strings', [(-12, 0, 2), (-5, 2, 2.2), (0, 2, 2.2)], -8)]),
    'quest': (138, [('flute', [(7, 0, .75), (9, .75, .25), (12, 1, 1), (16, 2, 2)], -2), ('harp', [(0, 0, 1), (4, .5, 1), (7, 1, 1), (12, 2, 3), (16, 2.12, 3)], -3),
                    ('strings', [(0, 2, 2), (7, 2, 2)], -8)]),
    'levelup': (160, [('trumpet', [(0, 0, .5), (0, .5, .25), (4, .75, .25), (7, 1, .5), (12, 1.5, 2.5)], -3), ('horn', [(-12, 0, 1), (-5, 1, .5), (4, 1.5, 2.5), (-5, 1.5, 2.5)], -6),
                      ('celesta', [(12, 1.5, 1), (16, 1.75, 1), (19, 2, 1), (24, 2.25, 2)], -6), ('cymbal', [(None, 1.5, 2)], -14)]),
    'victory': (126, [('trumpet', [(0, 0, .67), (0, .67, .33), (5, 1, 1), (4, 2, .67), (7, 2.67, .33), (12, 3, 4)], -2), ('horn', [(-12, 0, 1), (-7, 1, 1), (-5, 2, 1), (0, 3, 4), (4, 3, 4)], -5),
                      ('strings', [(-12, 0, 3), (0, 3, 4), (4, 3, 4), (7, 3, 4), (12, 3, 4)], -6), ('timpani', [(-24, 0, 1), (-19, 2, 1), (-24, 3, 3)], -4), ('cymbal', [(None, 3, 4)], -10)]),
    'gameover': (66, [('strings', [(3, 0, 1.5), (2, 1.5, 1), (0, 2.5, 3)], -2), ('cello', [(-12, 0, 1.5), (-13, 1.5, 1), (-16, 2.5, 3)], -4), ('piano', [(-24, 0, 2), (-21, .5, 2), (-17, 1, 3), (-28, 2.5, 4)], -4)]),
    'rest': (84, [('harp', [(-12, 0, 2), (-5, .5, 2), (2, 1, 2), (4, 1.5, 2), (11, 2, 4)], -1), ('choir', [(-5, 1, 3), (0, 1, 3), (4, 1, 3)], -9)]),
    'warning': (120, [('horn', [(-12, 0, .4), (-11, .5, .4), (-12, 1, 1.6), (-6, 1, 1.6)], -1), ('tremolo', [(-12, 0, 2.6), (-6, 0, 2.6)], -7), ('timpani', [(-24, 0, 1), (-24, 1, 2)], -4)]),
}


@effect('jingle')
def jingle(rng, kind='item', root='D5', space='hall'):
    """A few played notes: item ability secret quest levelup victory gameover rest warning. Lower the music under it."""
    from . import drums, voices
    from .core import trim
    from .mix import Mix
    bpm, parts = JINGLES[kind]
    beat, r = 60 / bpm, midi(root)
    end = max(at + ln for _, notes, _ in parts for _, at, ln in notes) * beat + 2.6
    m = Mix(end, space=space, loop=False)
    for i, (name, notes, level) in enumerate(parts):
        fn = getattr(voices, name, None) or getattr(drums, name)
        for note, at, ln in notes:
            when = at * beat + (rng.uniform(0, 0.012) if at else 0)
            vel = rng.uniform(0.76, 0.86)
            sound = fn(vel=vel) if note is None else fn(midi_hz(r + note), ln * beat + (1.0 if getattr(fn, 'kind', '') == 'pluck' else 0), vel=vel)
            m.add(sound, when, trim(fn) * db(level), (-0.35, 0.35, 0.0, 0.2, -0.2)[i % 5], 0.35)
    return sum(m.buses().values())


# --------------------------------------------------------------------------------------- seamless ambience

def _circle(n, rng, low, high, tilt=-3.0):
    return np.stack([shaped_noise(rng, n, low, high, tilt) for _ in range(2)])


def _swell(n, rng, detail, depth):
    return np.stack([np.clip(1 + depth * drift(n, detail, rng), 0, None)] * 2)


def _gusty(n, rng, low, high, cycles, shift=0.8):
    """Wind through a gap: noise whose pitch and strength wander together. Circular."""
    bands = 6
    edges = np.geomspace(low, high, bands + 1)
    x = np.zeros((2, n))
    where = 0.5 + 0.5 * shift * drift(n, cycles, rng)
    for i in range(bands):
        w = np.exp(-0.5 * (((i + 0.5) / bands - where) / 0.17) ** 2)
        x += _circle(n, rng, edges[i], edges[i + 1], 0.0) * w
    return x * (0.35 + 0.65 * where ** 1.5)


def bed(kind: str = 'wind', seconds: float = 30.0, strength: float = 0.5, seed: int = 1, level: float = 0.0) -> np.ndarray:
    """A seamless background loop: wind blizzard rain storm river waves underwater fire cave forest night swamp
    city_hum machine drone dread void. `strength` 0..1. Use 25 seconds or more so nobody hears it repeat."""
    n, rng = _s(seconds), rng_for('bed', kind, seed)
    k = max(2, int(seconds / 4))
    s = strength

    def drops(per_second, grain, width=0.9):
        return scatter(n, rng, per_second * seconds, grain, None, True, width)
    if kind == 'wind':
        x = _gusty(n, rng, 160, 1500 + 1500 * s, k) + 0.25 * _circle(n, rng, 60, 220) + 0.18 * s * _gusty(n, rng, 1800, 7000, k + 2)
    elif kind == 'blizzard':
        x = 1.2 * _gusty(n, rng, 220, 2600, k + 3) + 0.5 * _circle(n, rng, 50, 260) + 0.4 * _gusty(n, rng, 2500, 11000, k + 4)
    elif kind in ('rain', 'storm'):
        x = 0.55 * _circle(n, rng, 900, 9000, -2.5) * _swell(n, rng, k, 0.15) + 0.35 * _circle(n, rng, 150, 900) * _swell(n, rng, k, 0.2)
        x += (0.5 + 0.4 * s) * drops(60 + 160 * s, lambda r, u: tick(r, 1200, 7500, (300, 1800)))
        x += 0.45 * drops(7, lambda r, u: bubble(r, 500, 1900))
        if kind == 'storm':
            x += 0.8 * _gusty(n, rng, 130, 900, k)
            for at in (0.21, 0.63):
                roll = _unit(thunder.__wrapped__(rng, 0.15)) * 2.2
                idx = (np.arange(roll.shape[1]) + int((at + rng.uniform(-.05, .05)) * n)) % n
                x[:, idx[:n]] += roll[:, :n]
    elif kind == 'river':
        x = 0.5 * _circle(n, rng, 250, 3500, -3.5) * _swell(n, rng, k * 3, 0.25) + 0.25 * _circle(n, rng, 70, 300) + 0.10 * _circle(n, rng, 3500, 11000)
        x += (0.6 + 0.5 * s) * drops(45 + 60 * s, lambda r, u: bubble(r, 260, 1700))
    elif kind == 'waves':
        count = max(2, round(seconds / 7.5))
        u = (np.arange(n) / n * count) % 1.0
        surf = np.where(u < 0.34, (u / 0.34) ** 2.2, np.exp(-(u - 0.34) * 4.4))
        surf = np.stack([surf, np.roll(surf, _s(0.25))])
        x = 1.1 * _circle(n, rng, 180, 1600) * surf + 0.8 * _circle(n, rng, 1600, 9000) * surf ** 1.7 + 0.25 * _circle(n, rng, 50, 200)
    elif kind == 'underwater':
        x = 1.0 * _circle(n, rng, 40, 260, -5) * _swell(n, rng, k, 0.4) + 0.10 * _circle(n, rng, 260, 900)
        x += 0.35 * drops(5 + 8 * s, lambda r, u: bubble(r, 170, 800))
    elif kind == 'fire':
        x = 0.6 * _circle(n, rng, 60, 420, -4) * _swell(n, rng, k * 14, 0.7) + 0.16 * _circle(n, rng, 500, 5000) * _swell(n, rng, k * 9, 0.6)
        x += 0.9 * drops(9 + 22 * s, lambda r, u: tick(r, 700, 6500, (250, 2200)) * 1.4) + 0.5 * drops(1.2, lambda r, u: tick(r, 300, 1400, (60, 160)) * 1.6)
    elif kind == 'cave':
        x = 0.55 * _circle(n, rng, 40, 220, -5) * _swell(n, rng, k, 0.35) + 0.12 * _gusty(n, rng, 300, 900, k)
        x += 0.7 * _reverb_loop(drops(0.5 + 0.9 * s, lambda r, u: bubble(r, 700, 2400) * 1.4), 'cave')
    elif kind == 'forest':
        x = 0.35 * _gusty(n, rng, 500, 4500, k) + 0.08 * _circle(n, rng, 80, 300)
        x += 0.20 * _reverb_loop(drops(0.35 + 0.7 * s, _bird), 'open')
    elif kind in ('night', 'swamp'):
        x = 0.16 * _circle(n, rng, 100, 700) * _swell(n, rng, k, 0.3) + 0.05 * _circle(n, rng, 4000, 9000)
        for i in range(3 + int(3 * s)):
            f, rate = rng.uniform(3600, 5200), max(1, round(rng.uniform(1.6, 3.0) * seconds))
            x += rng.uniform(0.02, 0.07) * _cricket(n, f, rate, rng)
        if kind == 'swamp':
            x += 0.5 * drops(2.5, lambda r, u: bubble(r, 130, 480)) + 0.35 * drops(0.7 + s, _frog)
    elif kind == 'city_hum':
        x = 0.8 * _circle(n, rng, 45, 400, -4) * _swell(n, rng, k, 0.25) + 0.12 * _circle(n, rng, 400, 3000) * _swell(n, rng, k * 2, 0.3)
    elif kind == 'machine':
        x = 0.25 * _circle(n, rng, 90, 1800, -4) + sum(0.35 / (i + 1) * np.stack([_steady(n, 55 * (i + 1), rng) for _ in range(2)]) for i in range(5))
        beat = max(1, round(seconds * 1.5))
        x *= 1 + 0.35 * lfo(n, beat) ** 3
        x += 0.4 * scatter(n, rng, 0.5 * seconds, lambda r, u: tick(r, 400, 1900, (20, 60)), None, True)
    elif kind in ('drone', 'dread', 'void'):
        root = {'drone': 55.0, 'dread': 43.65, 'void': 32.70}[kind]
        ratios = {'drone': (1, 1.5, 2, 3, 4), 'dread': (1, 1.06, 2, 2.83, 4.24, 5.98), 'void': (1, 1.5, 2.25, 4, 6)}[kind]
        x = np.zeros((2, n))
        for i, ratio in enumerate(ratios):
            slow = np.clip(0.5 + 0.6 * drift(n, k, rng), 0, None)
            x += np.stack([_steady(n, root * ratio * 2 ** (rng.normal(0, 5) / 1200), rng) for _ in range(2)]) * slow / (1 + 0.6 * i)
        x += {'drone': .10, 'dread': .25, 'void': .18}[kind] * _gusty(n, rng, 200, 1600, k)
        x += 0.35 * _circle(n, rng, 35, 120, -4)
        if kind == 'dread':
            x += 0.10 * _reverb_loop(drops(0.25, lambda r, u: _groan(r)), 'cathedral')
    else:
        raise ValueError(f'no bed {kind!r}; choose from {", ".join(BEDS)}')
    x = spectral(x, lambda f: hp_gain(f, 30, 2))
    x *= db(-30.0 + level - lufs(x))
    top = true_peak(x)
    return (x * db(min(0.0, -6.0 - top))).astype(np.float32)


BEDS = ('wind', 'blizzard', 'rain', 'storm', 'river', 'waves', 'underwater', 'fire', 'cave', 'forest', 'night', 'swamp', 'city_hum',
        'machine', 'drone', 'dread', 'void')


def _steady(n, f, rng):
    """A sine that closes on itself over the loop."""
    return np.sin(2 * np.pi * (round(f * n / SR) * np.arange(n) / n + rng.random()))


def _reverb_loop(x, space):
    from .mix import room
    n, ir = x.shape[1], room(space, 5)
    k = ir.shape[1]
    y = np.pad(x, ((0, 0), (k, 0)), mode='wrap')
    m = fast_size(y.shape[1] + k)
    return x + 0.8 * np.fft.irfft(np.fft.rfft(y, m) * np.fft.rfft(ir, m), m)[:, k:k + n]


def _bird(r, u):
    """One short call: two to five chirps with their own turn of phrase."""
    base, out = r.uniform(2300, 4600), []
    bend = r.uniform(-0.45, 0.6)
    for _ in range(int(r.integers(2, 6))):
        n = _s(r.uniform(0.05, 0.13))
        out += [glide(n, [(0, base), (0.4, base * 2 ** (bend * 0.7)), (1, base * 2 ** bend)]) * curve(n, [(0, 0), (.2, 1), (.7, .7), (1, 0)]), np.zeros(_s(r.uniform(0.03, 0.11)))]
    return np.concatenate(out) * r.uniform(0.25, 1.0)


def _cricket(n, f, chirps, rng):
    u = (np.arange(n) / n * chirps + rng.random()) % 1.0
    trill = np.clip(np.sin(2 * np.pi * u / 0.4 * 3), 0, 1) * (u < 0.4)
    slow = np.clip(0.6 + 0.6 * drift(n, 5, rng), 0, 1)
    a = (rng.uniform(-0.9, 0.9) + 1) * np.pi / 4
    x = _steady(n, f, rng) * trill * slow
    return np.stack([x * np.cos(a), x * np.sin(a)])


def _frog(r, u):
    n, f = _s(r.uniform(0.18, 0.4)), r.uniform(95, 190)
    t = np.arange(n) / SR
    pulses = np.clip(np.sin(2 * np.pi * r.uniform(28, 44) * t), 0, 1) ** 2
    return glide(n, [(0, f * 3), (1, f * 3.4)], ((1, 1), (2, .5), (3, .6), (5, .2))) * pulses * curve(n, [(0, 0), (.1, 1), (.8, .8), (1, 0)]) * 0.5


def _groan(r):
    n, f = _s(r.uniform(1.2, 2.6)), r.uniform(70, 160)
    return glide(n, [(0, f), (0.5, f * r.uniform(1.05, 1.3)), (1, f * 0.9)], ((1, 1), (1.98, .6), (2.7, .4), (4.1, .2)), r, 0.4) * curve(n, [(0, 0), (.4, 1), (1, 0)])


# --------------------------------------------------------------------------------------------------- files

def save(sound, path, mono: bool = False, ogg: bool = False) -> Path:
    """Write an effect. `mono=True` for sounds the engine places in the world; keep stereo for UI, jingles and beds."""
    from .mix import encode_audio, write_wav
    x = np.atleast_2d(sound)
    if mono and x.shape[0] == 2:
        side = x[0] + x[1]
        x = side[None] * float(np.sqrt((x ** 2).sum() / 2 / max((side ** 2).sum(), 1e-12)))
    path = Path(path).with_suffix('.wav')
    write_wav(path, x)
    if ogg:
        encode_audio(path, path.with_suffix('.ogg'))
    return path


def save_set(folder, recipes: dict, variants: int = 4, mono: bool = False, ogg: bool = False) -> list[dict]:
    """Render a pack: {'name': recipe, 'other': (recipe, {'setting': value}), 'third': (recipe, {...}, how many)}."""
    rows = []
    for name, spec in recipes.items():
        fn, kw, count = (tuple(spec) + ({}, variants))[:3] if isinstance(spec, tuple) and len(spec) == 3 else \
            ((spec[0], spec[1], variants) if isinstance(spec, tuple) else (spec, {}, variants))
        for v in range(count):
            x = fn(variant=v, **kw)
            file = save(x, Path(folder) / (f'{name}_{v + 1}' if count > 1 else name), mono, ogg)
            rows.append({'file': file.name, 'seconds': round(x.shape[1] / SR, 3), 'loudness': round(loudest(x), 1),
                         'true_peak': round(true_peak(x), 1), 'role': getattr(fn, 'role', '')})
    return rows


def save_bed(path, kind: str, seconds: float = 30.0, strength: float = 0.5, seed: int = 1, level: float = 0.0, ogg: bool = True) -> Path:
    """Render an ambience bed as a loop, with loop points."""
    from .mix import encode_audio, write_wav
    x = bed(kind, seconds, strength, seed, level)
    path = Path(path).with_suffix('.wav')
    write_wav(path, x, loop=(0, x.shape[1]))
    if ogg:
        encode_audio(path, path.with_suffix('.ogg'), tags={'title': kind, 'comment': 'Made with Maestro 2.0', 'LOOPSTART': 0, 'LOOPLENGTH': x.shape[1]})
    return path

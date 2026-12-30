"""The synthesis machinery behind every Maestro 2 voice. Use it to design new instruments.

Four building blocks:
  `section`  several independent players of one wavetable, spread in stereo (strings, choir, pads, brass)
  `solo`     one player and a whole phrase: glides, breaths and one continuous vibrato (flute, cello, voice)
  `modal`    a struck or plucked object as a list of ringing modes (piano, harp, bells, bars, drums)
  `banded`   noise whose bands die away at different speeds (cymbals, snares, breath, impacts)

`@voice(...)` turns a function into an instrument: note names, a bounded cache, click-free edges, a level
for `vel`, and a `variant` seed so repeated notes are never the same recording twice.
"""
from __future__ import annotations

import functools
import threading
from collections import OrderedDict

import numpy as np

from .dsp import SR, db, fast_size, hz, loudness_curve, ramp, seed_of
from .levels import LEVELS

TAB = 8192          # wavetable length
CTRL = 64           # samples per control step: pitch and level curves are drawn at ~690 Hz
VOICES: dict[str, 'object'] = {}
_STEP = np.arange(CTRL) / CTRL


# ------------------------------------------------------------------------------------------- the cache

class _Cache:
    """Least-recently-used, limited by memory rather than by count; two threads never render the same note twice."""

    def __init__(self, limit_mb: int = 700):
        self.limit, self.used, self.data = limit_mb * 1_000_000, 0, OrderedDict()
        self.lock, self.busy = threading.Lock(), {}

    def get(self, key, make):
        with self.lock:
            hit = self.data.get(key)
            if hit is not None:
                self.data.move_to_end(key)
                return hit
            waiting = self.busy.get(key)
            if waiting is None:
                self.busy[key] = threading.Event()
        if waiting is not None:
            waiting.wait()
            return self.get(key, make)
        try:
            value = make()
            value.flags.writeable = False      # a cached note must never be edited in place
            with self.lock:
                self.data[key] = value
                self.used += value.nbytes
                while self.used > self.limit and len(self.data) > 1:
                    self.used -= self.data.popitem(last=False)[1].nbytes
        finally:
            with self.lock:
                self.busy.pop(key).set()
        return value


CACHE = _Cache()


def voice(kind: str, low: str = 'C1', high: str = 'C7', ref: str = 'A4', ref_dur: float = 1.0,
          level: float = 1.0, phrase=None):
    """Register an instrument. `kind`: 'sustain' | 'pluck' | 'drum' | 'fx'. `low`-`high` is its written range."""
    gain = level

    def wrap(fn):
        level, known_trim = LEVELS.get(fn.__name__, (gain, None))
        pitched = kind in ('sustain', 'pluck')

        @functools.wraps(fn)
        def call(*args, **kw):
            if args and isinstance(args[0], str):
                args = (hz(args[0]),) + args[1:]
            if isinstance(kw.get('f'), str):
                kw['f'] = hz(kw['f'])
            vel = float(kw.get('vel', 0.8))
            key = (fn.__module__, fn.__name__, args, tuple(sorted(kw.items())))

            def make():
                out = np.asarray(fn(*args, **kw), dtype=np.float64) * (level * (max(vel, 0.02) / 0.8) ** 1.5)
                return out.astype(np.float32)
            return CACHE.get(key, make)

        call.kind, call.low, call.high, call.pitched = kind, low, high, pitched
        call.ref, call.ref_dur, call.phrase, call._trim = ref, ref_dur, None, known_trim
        if phrase is not None:
            def play(notes, **kw):
                notes = tuple((float(a), float(d), hz(f) if isinstance(f, str) else float(f), float(v))
                              for a, d, f, v in notes)
                key = (fn.__module__, fn.__name__, 'phrase', notes, tuple(sorted(kw.items())))
                return CACHE.get(key, lambda: (phrase(notes, **kw) * level).astype(np.float32))
            call.phrase = play
        VOICES[fn.__name__] = call
        return call
    return wrap


def loudest(x) -> float:
    """Loudness of the loudest 0.4 s of a sound, as the mixer would place it in the centre."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0) * np.sqrt(0.5)
    w = int(0.4 * SR)
    x = np.concatenate([x, np.zeros((2, w))], axis=1)
    return float(loudness_curve(x, SR, 0.4, 0.1).max())


def reference(fn):
    """The note a voice is levelled by."""
    if getattr(fn, 'pitched', True):
        return fn(hz(getattr(fn, 'ref', 'A4')), getattr(fn, 'ref_dur', 1.0))
    return fn()


def trim(fn) -> float:
    """Linear gain that brings a voice to the shared nominal loudness (its own reference note at vel 0.8).

    Built-in voices have it on file (levels.py); voices you add yourself are measured once per run.
    """
    got = getattr(fn, '_trim', None)
    if got is None:
        got = db(-20.0 - loudest(reference(fn)))
        try:
            fn._trim = got
        except AttributeError:
            pass
    return got


def rng_for(*parts) -> np.random.Generator:
    return np.random.default_rng(seed_of(*parts))


# ------------------------------------------------------------------------------------ control signals

def ctl(n: int) -> np.ndarray:
    """Control times (seconds) covering `n` samples."""
    return np.arange(0, n + 2 * CTRL, CTRL) / SR


def up(c: np.ndarray, n: int) -> np.ndarray:
    """Control curve -> audio rate."""
    k = n // CTRL + 1
    if len(c) < k + 1:
        c = np.concatenate([c, np.full(k + 1 - len(c), c[-1])])
    return (c[:k, None] + (c[1:k + 1] - c[:k])[:, None] * _STEP).ravel()[:n]


def phase(freq_c: np.ndarray, n: int, start: float = 0.0) -> np.ndarray:
    """Frequency curve (Hz, control rate) -> phase in cycles at audio rate."""
    return up(np.concatenate([[0.0], np.cumsum(freq_c[:-1])]) * CTRL / SR + start, n)


def wander(tc: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Slow, smooth random movement (about unit size) with `rate` changes a second."""
    pts = rng.standard_normal(int(tc[-1] * rate) + 4)
    u = tc * rate
    k = u.astype(int)
    s = u - k
    s = s * s * (3 - 2 * s)
    return pts[k] * (1 - s) + pts[k + 1] * s


# ------------------------------------------------------------------------------------------ wavetables

def table(f: float, shape, top: float = 17000.0, phases: np.ndarray | None = None) -> np.ndarray:
    """One cycle whose harmonic levels are `shape(h, h * f)`. Nothing above `top` Hz, so it cannot alias."""
    count = int(max(1, min(TAB // 4, top // f)))
    h = np.arange(1, count + 1, dtype=np.float64)
    spec = np.zeros(TAB // 2 + 1, dtype=complex)
    spec[1:count + 1] = np.asarray(shape(h, h * f), dtype=float) * TAB / 2 * -1j
    if phases is not None:
        spec[1:count + 1] *= np.exp(1j * phases[:count])
    wave = np.fft.irfft(spec, TAB)
    return np.append(wave, wave[0])


def read(tables, ph: np.ndarray, blend: np.ndarray | None = None) -> np.ndarray:
    """Play a table, or morph from the first of a pair to the second with `blend` 0..1."""
    n = len(ph)
    out = np.empty(n)
    a, da = tables[0][:-1], np.diff(tables[0])
    two = blend is not None and len(tables) > 1
    if two:
        b, db_ = tables[1][:-1], np.diff(tables[1])
    for i in range(0, n, 4096):                  # small blocks stay inside the processor's cache
        x = ph[i:i + 4096] * TAB
        k = np.floor(x)
        x -= k
        k = k.astype(np.int64) & (TAB - 1)
        lo = a.take(k) + x * da.take(k)
        if two:
            lo += blend[i:i + 4096] * (b.take(k) + x * db_.take(k) - lo)
        out[i:i + 4096] = lo
    return out


def section(f, n, rng, tables, env, blend=None, players=6, cents=5.0, onset=0.02, vib=(5.6, 0.008, 0.25),
            width=0.8, wobble=2.5) -> np.ndarray:
    """An ensemble in stereo. Every player has their own tuning, entry, vibrato, drift and seat.

    `env` and `blend` are control-rate curves. `vib` is (rate Hz, depth, delay s).
    """
    tc = ctl(n)
    out = np.zeros((2, n))
    seats = np.linspace(-1, 1, players) if players > 1 else np.zeros(1)
    rng.shuffle(seats)
    mix = None if blend is None or len(tables) < 2 else up(np.broadcast_to(np.asarray(blend, float), tc.shape), n)
    for p in range(players):
        late = rng.uniform(0, onset)
        depth = vib[1] * rng.uniform(0.75, 1.25)
        v = depth * ramp(tc, vib[2] * rng.uniform(0.7, 1.3), 0.45) * np.sin(
            2 * np.pi * (vib[0] * rng.uniform(0.92, 1.08) * tc + rng.random()))
        cents_now = rng.normal(0, cents) + wobble * wander(tc, 4.0, rng)
        ph = phase(f * 2 ** (cents_now / 1200) * (1 + v), n, rng.random())
        level = np.interp(tc - late, tc, env, left=0.0) * (1 + 0.08 * wander(tc, 3.0, rng))
        mono = read(tables, ph, mix) * up(level, n)
        a = (seats[p] * width + 1) * np.pi / 4
        out[0] += mono * np.cos(a)
        out[1] += mono * np.sin(a)
    return out / np.sqrt(players)


# --------------------------------------------------------------------------------------- solo phrases

def solo(notes, tables_of, rng, *, attack=0.05, release=0.15, glide=0.06, vib=(5.5, 0.008, 0.28),
         scoop=0.0, dip=0.25, swell=0.22, bright=0.5, wobble=2.0):
    """One player performing a phrase. `notes` = ((at, dur, hz, vel), ...) in seconds.

    Notes that touch are slurred: the pitch glides and the tone never stops. Notes with a gap are
    re-articulated. Returns (signal, level curve, pitch curve), both curves at audio rate.
    """
    notes = sorted(notes)
    end = max(a + d for a, d, _, _ in notes)
    n = int((end + release + 0.03) * SR)
    tc = ctl(n)
    logf = np.full(len(tc), np.log2(notes[0][2]))
    amp, depth, hot = np.zeros(len(tc)), np.zeros(len(tc)), np.zeros(len(tc))
    for i, (a, d, f, v) in enumerate(notes):
        prev_end = notes[i - 1][0] + notes[i - 1][1] if i else -9.0
        nxt = notes[i + 1][0] if i + 1 < len(notes) else 1e9
        tied_in, tied_out = a - prev_end < 0.03, nxt - (a + d) < 0.03
        g = min(glide, d * 0.45)
        w = ramp(tc, a - 0.4 * g, g) if tied_in else (tc >= a - 0.004).astype(float)
        target = np.log2(f) - (0.0 if tied_in else scoop * np.exp(-np.maximum(tc - a, 0) / 0.035))
        logf = logf * (1 - w) + target * w
        rise = ramp(tc, a - 0.4 * g, g) if tied_in else ramp(tc, a, min(attack, d * 0.6))
        if tied_out:
            g2 = min(glide, notes[i + 1][1] * 0.45)
            fall = 1 - ramp(tc, nxt - 0.4 * g2, g2)
        else:
            fall = 1 - ramp(tc, a + d, min(release, max(0.03, nxt - a - d)))
        u = np.clip((tc - a) / max(d, 1e-3), 0, 1)
        arch = 1 + swell * min(1.0, d / 1.2) * (np.sin(np.pi * u ** 0.8) - 0.3)
        level = (v / 0.8) ** 1.5 * rise * fall * arch
        if tied_in:
            level = level * (1 - dip * np.exp(-((tc - a) / 0.03) ** 2))
        amp += level
        hot += rise * fall * np.clip(v, 0, 1.2)
        depth += rise * fall * ramp(tc, a + vib[2] * (0.6 if tied_in else 1.0), 0.4) * min(1.0, d / 0.5)
    rate = vib[0] * (1 + 0.05 * wander(tc, 1.5, rng))
    wob = np.sin(2 * np.pi * np.cumsum(rate) * CTRL / SR)
    pitch = 2 ** logf * (1 + vib[1] * depth * wob) * 2 ** (wobble * wander(tc, 3.5, rng) / 1200)
    top = 2 ** logf.max()
    level = amp * (1 + 10 * vib[1] * depth * wob)
    blend = np.clip(bright + 0.9 * (hot - 0.8) + 14 * vib[1] * depth * wob - 0.35 * (1 - np.minimum(amp, 1)), 0, 1)
    sig = read(tables_of(top), phase(pitch, n, 0.0), up(blend, n)) * up(np.maximum(level, 0), n)
    return sig, up(np.maximum(level, 0), n), up(pitch, n)


# ------------------------------------------------------------------------------------- struck objects

def modal(n: int, modes, rng, width: float = 0.35, attack: float = 0.0015) -> np.ndarray:
    """Sum of ringing modes in stereo. `modes` = [(Hz, level, decay per second), ...]."""
    keep = np.array([m[:3] for m in modes if 15.0 < m[0] < 18500.0 and abs(m[1]) > 1e-5], dtype=float)
    out = np.zeros((2, n))
    if len(keep):
        f, a, d = keep.T
        pole = (2j * np.pi * f - d) / SR
        angle = (rng.uniform(-width, width, len(f)) + 1) * np.pi / 4
        turn = rng.random(len(f))
        for i in range(1, len(f)):               # twin strings are struck together, so they start in step
            if abs(f[i] / f[i - 1] - 1) < 0.004:
                turn[i] = turn[i - 1] + rng.normal(0, 0.05)
        first = a * np.exp(2j * np.pi * turn)
        # Every mode is a rotating, shrinking vector: one short block of it, times its value at each block
        # start, is a matrix product, which is far quicker than calling sin() for every sample.
        block = 512
        inside = np.exp(pole[:, None] * np.arange(block))
        starts = np.exp(np.maximum(pole[None, :].real * block * np.arange(n // block + 1)[:, None], -80)
                        + 1j * pole[None, :].imag * block * np.arange(n // block + 1)[:, None])
        for ch, g in enumerate((np.cos(angle), np.sin(angle))):
            out[ch] = ((starts * (first * g)) @ inside).imag.ravel()[:n]
    if attack > 0:
        k = min(n, int(attack * SR) + 1)
        out[:, :k] *= np.arange(k) / max(attack * SR, 1.0)
    return out


def banded(n: int, rng, bands, attack: float = 0.001, stereo: bool = True) -> np.ndarray:
    """Noise in bands that fade separately. `bands` = [(low Hz, high Hz, level, decay per second), ...]."""
    t = np.arange(n) / SR
    out = np.zeros((2 if stereo else 1, n))
    m = fast_size(n)
    f = np.fft.rfftfreq(m, 1 / SR)
    for ch in range(out.shape[0]):
        spec = np.fft.rfft(rng.standard_normal(n), m)
        for low, high, a, d in bands:
            g = 1 / np.sqrt((1 + (low / np.maximum(f, 1)) ** 6) * (1 + (f / high) ** 6))
            # Unit loudness whatever the bandwidth, so `level` means the same for every band.
            out[ch] += a * np.exp(-d * t) * np.fft.irfft(spec * g, m)[:n] / np.sqrt(np.mean(g ** 2) + 1e-12)
    out *= np.clip(t / max(attack, 1e-5), 0, 1)
    return out


def resonances(f, peaks):
    """Sum of resonant peaks [(Hz, level, bandwidth Hz), ...] as a filter gain."""
    g = np.zeros_like(f)
    for c, a, bw in peaks:
        g += a / np.sqrt(1 + ((f - c) / (bw / 2)) ** 2)
    return g


def shape_with(x: np.ndarray, gain_of) -> np.ndarray:
    """Filter a note by an arbitrary gain curve `gain_of(f)`, the way a body does it: minimum phase, so the
    ring follows the attack and nothing is heard before it."""
    m, n = 8192, x.shape[-1]
    g = np.asarray(gain_of(np.fft.rfftfreq(m, 1.0 / SR)), dtype=float)
    cep = np.fft.irfft(np.log(np.maximum(g, g.max() * 1e-5)), m)
    cep[1:m // 2] *= 2.0
    cep[m // 2 + 1:] = 0.0
    ring = np.fft.irfft(np.exp(np.fft.rfft(cep)), m)
    size = fast_size(n + m)
    return np.fft.irfft(np.fft.rfft(x, size, axis=-1) * np.fft.rfft(ring, size), size, axis=-1)[..., :n]

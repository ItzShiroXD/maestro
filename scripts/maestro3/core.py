"""The synthesis machinery behind every Maestro 3 voice. Use it to design new instruments.

Five building blocks:
  `section`        several independent players of one wavetable, spread in stereo
  `section_phrase` an ensemble performing a whole legato phrase with slurs, bow/breath transitions & articulations
  `solo`           one player performing a whole phrase with pitch-tracked wavetables, glides, bends & vibrato
  `modal`          a struck or plucked object as a list of ringing modes (piano, harp, bells, bars, drums)
  `banded`         noise whose bands die away at different speeds (cymbals, snares, breath, consonants, impacts)

`@voice(...)` turns a function into an instrument: note names, a bounded cache, click-free edges, velocity
brightness, and a `variant` seed so repeated notes are never the same recording twice.
"""
from __future__ import annotations

import functools
import threading
from collections import OrderedDict

import numpy as np

from .dsp import SR, db, fast_size, hz, loudness_curve, minphase_filter, ramp, seed_of
from .levels import LEVELS

TAB = 8192          # wavetable length
CTRL = 64           # samples per control step (~690 Hz)
VOICES: dict[str, object] = {}
_STEP = np.arange(CTRL) / CTRL
_DRAFT_MODE = False


def set_draft(enabled: bool) -> None:
    """Fast sketch flag (visible across worker threads; reduces section player counts for rapid auditioning)."""
    global _DRAFT_MODE
    _DRAFT_MODE = bool(enabled)


def is_draft() -> bool:
    return _DRAFT_MODE


# ------------------------------------------------------------------------------------------- the cache

class _Cache:
    """Least-recently-used, limited by memory rather than by count; two threads never render the same note twice."""

    def __init__(self, limit_mb: int = 850):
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
            value.flags.writeable = False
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
_TABLE_CACHE: OrderedDict = OrderedDict()
_TABLE_LOCK = threading.Lock()


def voice(kind: str, low: str = 'C1', high: str = 'C7', ref: str = 'A4', ref_dur: float = 1.0,
          level: float = 1.0, phrase=None):
    """Register an instrument. `kind`: 'sustain' | 'pluck' | 'drum' | 'fx'. `low`-`high` is its written range."""
    gain = level

    def wrap(fn):
        level_val, known_trim = LEVELS.get(fn.__name__, (gain, None))
        pitched = kind in ('sustain', 'pluck')

        @functools.wraps(fn)
        def call(*args, **kw):
            if args and isinstance(args[0], str):
                args = (hz(args[0]),) + args[1:]
            if isinstance(kw.get('f'), str):
                kw['f'] = hz(kw['f'])
            vel = float(kw.get('vel', 0.8))
            key = (fn.__module__, fn.__name__, is_draft(), args, tuple(sorted(kw.items())))

            def make():
                out = np.asarray(fn(*args, **kw), dtype=np.float64) * (level_val * (max(vel, 0.02) / 0.8) ** 1.5)
                return out.astype(np.float32)
            return CACHE.get(key, make)

        call.kind, call.low, call.high, call.pitched = kind, low, high, pitched
        call.ref, call.ref_dur, call.phrase, call._trim = ref, ref_dur, None, known_trim
        if phrase is not None:
            def play(notes, **kw):
                # Accept 4-tuples (at, dur, hz, vel) OR 5-tuples (at, dur, hz, vel, marks)
                norm = []
                for item in notes:
                    if len(item) == 4:
                        a, d, f, v = item
                        mk = ''
                    else:
                        a, d, f, v, mk = item
                    norm.append((float(a), float(d), hz(f) if isinstance(f, str) else float(f), float(v), str(mk)))
                tnotes = tuple(norm)
                key = (fn.__module__, fn.__name__, 'phrase', is_draft(), tnotes, tuple(sorted(kw.items())))
                return CACHE.get(key, lambda: (phrase(tnotes, **kw) * level_val).astype(np.float32))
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
    """Linear gain that brings a voice to the shared nominal loudness (-20 LUFS at vel 0.8)."""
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

def table(f: float, shape, top: float = 17000.0, phases: np.ndarray | None = None, cache_key=None) -> np.ndarray:
    """One cycle whose harmonic levels are `shape(h, h * f)`. Nothing above `top` Hz, so it cannot alias."""
    if cache_key is not None and phases is None:
        # Bucket frequency by quarter-semitone (~1.5%) so cache hits cleanly without audible pitch-timbre drift.
        bucket = int(round(np.log2(max(f, 10.0)) * 48))
        ck = (cache_key, bucket, int(top))
        with _TABLE_LOCK:
            hit = _TABLE_CACHE.get(ck)
            if hit is not None:
                _TABLE_CACHE.move_to_end(ck)
                return hit
    count = int(max(1, min(TAB // 4, top // max(f, 10.0))))
    h = np.arange(1, count + 1, dtype=np.float64)
    spec = np.zeros(TAB // 2 + 1, dtype=complex)
    spec[1:count + 1] = np.asarray(shape(h, h * f), dtype=float) * TAB / 2 * -1j
    if phases is not None:
        spec[1:count + 1] *= np.exp(1j * phases[:count])
    wave = np.fft.irfft(spec, TAB)
    out = np.append(wave, wave[0])
    if cache_key is not None and phases is None:
        out.flags.writeable = False
        with _TABLE_LOCK:
            _TABLE_CACHE[ck] = out
            while len(_TABLE_CACHE) > 2048:
                _TABLE_CACHE.popitem(last=False)
    return out


def read(tables, ph: np.ndarray, blend: np.ndarray | None = None) -> np.ndarray:
    """Play a table, or morph from the first of a pair to the second with `blend` 0..1."""
    n = len(ph)
    out = np.empty(n)
    a, da = tables[0][:-1], np.diff(tables[0])
    two = blend is not None and len(tables) > 1
    if two:
        b, db_ = tables[1][:-1], np.diff(tables[1])
    for i in range(0, n, 4096):
        x = ph[i:i + 4096] * TAB
        k = np.floor(x)
        x -= k
        k = k.astype(np.int64) & (TAB - 1)
        lo = a.take(k) + x * da.take(k)
        if two:
            lo += blend[i:i + 4096] * (b.take(k) + x * db_.take(k) - lo)
        out[i:i + 4096] = lo
    return out


def read_bank(bank_freqs: np.ndarray, bank_tables: list[tuple[np.ndarray, ...]], ph: np.ndarray,
              pitch_c: np.ndarray, blend: np.ndarray | None = None) -> np.ndarray:
    """Pitch-tracked wavetable playback: smoothly crossfades across tables spaced every 6 semitones
    so low notes stay full and high notes stay clean within wide melodic leaps."""
    if len(bank_tables) == 1:
        return read(bank_tables[0], ph, blend)
    n = len(ph)
    log_b = np.log2(bank_freqs)
    log_p = np.log2(np.maximum(pitch_c, 15.0))
    pos = np.interp(log_p, log_b, np.arange(len(bank_tables)))
    pos_a = up(pos, n)
    idx0 = np.clip(np.floor(pos_a).astype(np.int64), 0, len(bank_tables) - 2)
    frac = pos_a - idx0
    out = np.zeros(n)
    for bi in range(len(bank_tables)):
        w = np.where(idx0 == bi, 1.0 - frac, np.where(idx0 == bi - 1, frac, 0.0))
        nz = np.flatnonzero(w > 1e-4)
        if len(nz):
            b_slice = blend[nz] if blend is not None else None
            out[nz] += w[nz] * read(bank_tables[bi], ph[nz], b_slice)
    return out


def _pitch_bank(logf_min: float, logf_max: float, tables_of):
    """Build wavetable pairs spaced every 0.5 octave across a phrase's pitch span."""
    span = logf_max - logf_min
    if span < 0.45:
        f = 2.0 ** (logf_max + 0.05)
        return np.array([f]), [tables_of(f)]
    steps = max(2, int(np.ceil(span / 0.5)) + 1)
    # Build each band slightly above its upper pitch bound so it never aliases.
    grid = np.linspace(logf_min, logf_max, steps)
    freqs = 2.0 ** grid
    return freqs, [tables_of(float(f) * 1.18) for f in freqs]


def section(f, n, rng, tables, env, blend=None, players=6, cents=5.0, onset=0.02, vib=(5.6, 0.008, 0.25),
            width=0.8, wobble=2.5) -> np.ndarray:
    """An ensemble in stereo. Every player has their own tuning, entry, vibrato, drift and seat."""
    if is_draft() and players > 2:
        players = 2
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


# --------------------------------------------------------------------------- expressive phrase curves

def _unpack_notes(notes):
    out = []
    for item in notes:
        if len(item) == 4:
            out.append((float(item[0]), float(item[1]), float(item[2]), float(item[3]), ''))
        else:
            out.append((float(item[0]), float(item[1]), float(item[2]), float(item[3]), str(item[4])))
    return sorted(out, key=lambda x: x[0])


def _phrase_curves(notes, tc, *, attack, release, glide, vib, scoop, dip, swell):
    """Build control-rate (logf, amp, hot, depth, vib_boost, punch) across a phrase with articulations:
    `^` marcato/sfz, `/` upward scoop/rip, `\\` downward fall, `v` extra vibrato bloom."""
    logf = np.full(len(tc), np.log2(notes[0][2]))
    amp = np.zeros(len(tc))
    hot = np.zeros(len(tc))
    depth = np.zeros(len(tc))
    vboost = np.ones(len(tc))
    punch = np.zeros(len(tc))
    for i, (a, d, f, v, mk) in enumerate(notes):
        prev_end = notes[i - 1][0] + notes[i - 1][1] if i else -9.0
        nxt = notes[i + 1][0] if i + 1 < len(notes) else 1e9
        tied_in = (a - prev_end < 0.03) and ('/' not in mk)
        tied_out = (nxt - (a + d) < 0.03) and ('\\' not in mk)
        marc = '^' in mk
        att = min(attack * (0.45 if marc else 1.0), d * 0.55)
        g = min(glide, d * 0.45)
        w = ramp(tc, a - 0.4 * g, g) if tied_in else (tc >= a - 0.004).astype(float)
        # Expressive pitch scoop (`/`: upward rip/bend of ~3 semitones) and fall (`\\`: downward drop at end).
        sc = (0.25 if '/' in mk else scoop) if not tied_in else 0.0
        sc_tau = 0.055 if '/' in mk else 0.035
        target = np.log2(f) - sc * np.exp(-np.maximum(tc - a, 0) / sc_tau)
        if '\\' in mk and d > 0.08:
            fall_start = a + d * 0.62
            u_f = np.clip((tc - fall_start) / max(d * 0.45 + release * 0.4, 0.05), 0.0, 1.0)
            target = target - 0.35 * (u_f ** 1.8)
        logf = logf * (1 - w) + target * w
        rise = ramp(tc, a - 0.4 * g, g) if tied_in else ramp(tc, a, att)
        if tied_out:
            g2 = min(glide, notes[i + 1][1] * 0.45)
            fall = 1 - ramp(tc, nxt - 0.4 * g2, g2)
        else:
            fall = 1 - ramp(tc, a + d, min(release, max(0.03, nxt - a - d)))
        u = np.clip((tc - a) / max(d, 1e-3), 0, 1)
        arch = 1 + swell * min(1.0, d / 1.2) * (np.sin(np.pi * u ** 0.8) - 0.3)
        if marc:
            arch = arch * (1.0 + 0.32 * np.exp(-np.maximum(tc - a, 0.0) / 0.09))
            punch += rise * fall * 0.35 * np.exp(-np.maximum(tc - a, 0.0) / 0.11)
        level = (v / 0.8) ** 1.5 * rise * fall * arch
        if tied_in:
            # Repeated-pitch notes need a slightly clearer bow/tongue separation than moving-pitch slurs.
            same_pitch = abs(np.log2(f / max(notes[i - 1][2], 1.0))) < 0.01
            d_dip = min(0.75, dip * (1.6 if same_pitch else 1.0))
            level = level * (1 - d_dip * np.exp(-((tc - a) / 0.028) ** 2))
        amp += level
        hot += rise * fall * np.clip(v * (1.15 if marc else 1.0), 0, 1.35)
        vib_delay = vib[2] * (0.45 if 'v' in mk else 0.6 if tied_in else 1.0)
        depth += rise * fall * ramp(tc, a + vib_delay, 0.35) * min(1.0, d / 0.45)
        if 'v' in mk:
            vboost = np.maximum(vboost, 1.0 + 0.75 * rise * fall)
    return logf, amp, hot, depth, vboost, punch


# --------------------------------------------------------------------------------------- solo phrases

def solo(notes, tables_of, rng, *, attack=0.05, release=0.15, glide=0.06, vib=(5.5, 0.008, 0.28),
         scoop=0.0, dip=0.25, swell=0.22, bright=0.5, wobble=2.0):
    """One player performing a phrase with pitch-tracked wavetables, glides, bends, marcato and breaths."""
    notes = _unpack_notes(notes)
    end = max(a + d for a, d, _, _, _ in notes)
    n = int((end + release + 0.03) * SR)
    tc = ctl(n)
    logf, amp, hot, depth, vboost, punch = _phrase_curves(
        notes, tc, attack=attack, release=release, glide=glide, vib=vib, scoop=scoop, dip=dip, swell=swell)
    rate = vib[0] * (1 + 0.05 * wander(tc, 1.5, rng))
    wob = np.sin(2 * np.pi * np.cumsum(rate) * CTRL / SR)
    vdep = vib[1] * depth * vboost
    pitch = 2 ** logf * (1 + vdep * wob) * 2 ** (wobble * wander(tc, 3.5, rng) / 1200)
    level = np.maximum(amp * (1 + 10 * vdep * wob), 0.0)
    blend = np.clip(bright + 0.9 * (hot - 0.8) + punch + 14 * vdep * wob - 0.35 * (1 - np.minimum(amp, 1)), 0, 1)
    bfreqs, btabs = _pitch_bank(float(logf.min()), float(logf.max()), tables_of)
    sig = read_bank(bfreqs, btabs, phase(pitch, n, 0.0), pitch, up(blend, n)) * up(level, n)
    return sig, up(level, n), up(pitch, n)


# ------------------------------------------------------------------------------------ ensemble phrases

def section_phrase(notes, tables_of, rng, *, players=6, cents=5.5, onset=0.018, attack=0.06, release=0.20,
                   glide=0.045, vib=(5.5, 0.007, 0.25), scoop=0.004, dip=0.22, swell=0.20, bright=0.55,
                   width=0.80, wobble=2.5, per_player_post=None):
    """An entire orchestral or choir section performing a legato phrase in stereo.

    Each musician keeps continuous phase, seat pan, personal vibrato, micro-timing and tuning drift across
    slurred notes instead of re-attacking from silence on every beat.
    Returns `(stereo (2, n), amp_audio (n,), pitch_audio (n,))`.
    """
    notes = _unpack_notes(notes)
    if is_draft() and players > 2:
        players = 2
    end = max(a + d for a, d, _, _, _ in notes)
    n = int((end + release + 0.05) * SR)
    tc = ctl(n)
    logf, amp, hot, depth, vboost, punch = _phrase_curves(
        notes, tc, attack=attack, release=release, glide=glide, vib=vib, scoop=scoop, dip=dip, swell=swell)
    bfreqs, btabs = _pitch_bank(float(logf.min()), float(logf.max()), tables_of)
    base_pitch = 2.0 ** logf
    seats = np.linspace(-1, 1, players) if players > 1 else np.zeros(1)
    rng.shuffle(seats)
    out = np.zeros((2, n))
    for p in range(players):
        late = rng.uniform(0.0, onset)
        amp_p = np.interp(tc - late, tc, amp, left=0.0) * (1.0 + 0.07 * wander(tc, 2.8, rng))
        hot_p = np.interp(tc - late, tc, hot, left=0.0)
        dep_p = np.interp(tc - late, tc, depth * vboost, left=0.0) * rng.uniform(0.75, 1.25)
        logf_p = np.interp(tc - late, tc, logf, left=logf[0])
        rate = vib[0] * rng.uniform(0.92, 1.08) * (1 + 0.04 * wander(tc, 1.4, rng))
        wob = np.sin(2 * np.pi * (np.cumsum(rate) * CTRL / SR + rng.random()))
        cents_p = rng.normal(0, cents) + wobble * wander(tc, 3.6, rng)
        pitch_p = 2.0 ** logf_p * 2.0 ** (cents_p / 1200.0) * (1.0 + vib[1] * dep_p * wob)
        blend_p = np.clip(bright + 0.85 * (hot_p - 0.8) + punch - 0.30 * (1 - np.minimum(amp_p, 1)), 0.0, 1.0)
        mono = read_bank(bfreqs, btabs, phase(pitch_p, n, rng.random()), pitch_p, up(blend_p, n)) * up(np.maximum(amp_p, 0.0), n)
        if per_player_post is not None:
            mono = per_player_post(mono, p, players, float(np.median(pitch_p)))
        ang = (seats[p] * width + 1.0) * np.pi / 4.0
        out[0] += mono * np.cos(ang)
        out[1] += mono * np.sin(ang)
    out /= np.sqrt(players)
    return out, up(np.maximum(amp, 0.0), n), up(base_pitch, n)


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
        for i in range(1, len(f)):
            if abs(f[i] / f[i - 1] - 1) < 0.004:
                turn[i] = turn[i - 1] + rng.normal(0, 0.05)
        first = a * np.exp(2j * np.pi * turn)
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
            out[ch] += a * np.exp(-d * t) * np.fft.irfft(spec * g, m)[:n] / np.sqrt(np.mean(g ** 2) + 1e-12)
    out *= np.clip(t / max(attack, 1e-5), 0, 1)
    return out


def resonances(f, peaks):
    """Sum of resonant peaks [(Hz, level, bandwidth Hz), ...] as a filter gain."""
    g = np.zeros_like(f)
    for c, a, bw in peaks:
        g += a / np.sqrt(1 + ((f - c) / (bw / 2)) ** 2)
    return g


def shape_with(x: np.ndarray, gain_of, cache_key=None, size: int = 4096) -> np.ndarray:
    """Filter a note by an arbitrary minimum-phase body curve `gain_of(f)` (cached when `cache_key` is set)."""
    return minphase_filter(x, gain_of, size=size, loop=False, cache_key=cache_key)

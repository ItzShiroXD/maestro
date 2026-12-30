"""Signal tools shared by every Maestro 3 module: pitch, envelopes, minimum-phase and circular filters,
asymmetric tube saturation, band splitting, time-varying sweeps, noise and ITU-R BS.1770-4 loudness.

Everything is pure Python + NumPy and deterministic. Signals are float64, mono `(n,)` or stereo `(2, n)`.
"""
from __future__ import annotations

import re
import threading
import zlib
from collections import OrderedDict
from functools import lru_cache

import numpy as np

SR = 44100
_PC = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_NAMES = ('C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B')


# ---------------------------------------------------------------------------------------------- pitch

def midi(note) -> float:
    """'D4', 'f#3', 'Bb1', 'C-1' or a number -> MIDI note number (A4 = 69)."""
    if isinstance(note, (int, float, np.number)):
        return float(note)
    hit = re.fullmatch(r'([A-Ga-g])([#b]*)(-?\d+)', note.strip())
    if not hit:
        raise ValueError(f'not a note name: {note!r} (expected e.g. D4, F#3, Bb1)')
    letter, acc, octave = hit.groups()
    return float(_PC[letter.upper()] + acc.count('#') - acc.count('b') + 12 * (int(octave) + 1))


def midi_hz(number: float) -> float:
    return 440.0 * 2.0 ** ((number - 69.0) / 12.0)


def hz(note) -> float:
    """Note name -> frequency in Hz."""
    return midi_hz(midi(note))


def note_name(number: float) -> str:
    n = int(round(number))
    return f'{_NAMES[n % 12]}{n // 12 - 1}'


def seed_of(*parts) -> int:
    """A stable seed from any printable values (Python's hash() changes between runs)."""
    return zlib.crc32('|'.join(map(str, parts)).encode())


# --------------------------------------------------------------------------------- time and envelopes

def db(value: float) -> float:
    """Decibels -> linear gain."""
    return 10.0 ** (value / 20.0)


def to_db(value: float) -> float:
    return float(20.0 * np.log10(max(float(value), 1e-12)))


def axis(seconds: float) -> np.ndarray:
    return np.arange(max(1, int(round(SR * seconds)))) / SR


def ramp(t: np.ndarray, start: float, length: float) -> np.ndarray:
    """0 before `start`, a smooth rise over `length`, then 1."""
    u = np.clip((t - start) / max(length, 1e-5), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def ahr(t: np.ndarray, attack: float, hold: float, release: float) -> np.ndarray:
    """Attack / hold / release with smooth corners. `hold` is the note's written length."""
    return ramp(t, 0.0, attack) * (1.0 - ramp(t, hold, release))


def pluck_env(t: np.ndarray, attack: float = 0.002, end_fade: float = 0.06) -> np.ndarray:
    """Click-free edges for a sound that decays by itself."""
    return np.clip(t / max(attack, 1e-5), 0.0, 1.0) * np.clip((t[-1] - t) / max(end_fade, 1e-5), 0.0, 1.0)


# ------------------------------------------------------------------------------------ circular placing

def place(track: np.ndarray, event: np.ndarray, start: int) -> None:
    """Add a mono event to a mono track at a sample index, wrapping round the end as often as needed."""
    n = len(track)
    start %= n
    pos = 0
    while pos < len(event):
        take = min(n - start, len(event) - pos)
        track[start:start + take] += event[pos:pos + take]
        pos += take
        start = 0


def lfo(n: int, cycles: int, phase: float = 0.0) -> np.ndarray:
    """A sine with a whole number of cycles over `n` samples, so it loops exactly."""
    return np.sin(2.0 * np.pi * (cycles * np.arange(n) / n + phase))


def drift(n: int, cycles: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth, seamless random movement in about -1..1 with detail up to `cycles` per loop."""
    k = np.arange(1, max(2, cycles + 1))
    out = np.zeros(n)
    u = 2.0 * np.pi * np.arange(n) / n
    for c in k[-10:]:
        out += rng.normal() / np.sqrt(c) * np.sin(c * u + rng.uniform(0, 2 * np.pi))
    return out / (np.max(np.abs(out)) + 1e-9)


# ------------------------------------------------------------------------------------------- filters

_SMOOTH = np.array(sorted(a * b * c for a in 2 ** np.arange(6, 24) for b in (1, 3, 9) for c in (1, 5)))


def fast_size(n: int) -> int:
    """The next length whose Fourier transform is quick. Awkward lengths can be five times slower."""
    return int(_SMOOTH[np.searchsorted(_SMOOTH, n)]) if n <= _SMOOTH[-1] else int(n)


def _widen(x: np.ndarray, pad: int):
    """Lead a loop into itself at both ends, up to a quick length. Returns (longer signal, where x starts)."""
    n = x.shape[-1]
    extra = fast_size(n + 2 * pad) - n
    y = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad, extra - pad)], mode='wrap')
    half = pad // 2
    ease = 0.5 - 0.5 * np.cos(np.pi * (np.arange(half) + 0.5) / half)
    y[..., :half] *= ease
    y[..., -half:] *= ease[::-1]
    return y, pad


def spectral(x: np.ndarray, gain_of, sr: int = SR) -> np.ndarray:
    """Filter by a gain curve `gain_of(f)` with no change of length and no seam: the end leads into the start."""
    n = x.shape[-1]
    if n < 8192 or fast_size(n) == n:
        return np.fft.irfft(np.fft.rfft(x, axis=-1) * gain_of(np.fft.rfftfreq(n, 1.0 / sr)), n, axis=-1)
    y, at = _widen(x, min(n, sr))
    m = y.shape[-1]
    return np.fft.irfft(np.fft.rfft(y, axis=-1) * gain_of(np.fft.rfftfreq(m, 1.0 / sr)), m, axis=-1)[..., at:at + n]


_fft_apply = spectral


# Minimum-phase IR cache: eliminates repeated cepstral FFTs across thousands of notes and prevents
# pre-ringing before sharp transients on steep bus/master cuts.
_IR_CACHE: OrderedDict = OrderedDict()
_IR_LOCK = threading.Lock()


def minphase_ir(gain_of, size: int = 4096, sr: int = SR, cache_key=None) -> np.ndarray:
    """Real cepstrum minimum-phase impulse response for arbitrary magnitude curve `gain_of(f)`."""
    if cache_key is not None:
        ck = (cache_key, size, sr)
        with _IR_LOCK:
            hit = _IR_CACHE.get(ck)
            if hit is not None:
                _IR_CACHE.move_to_end(ck)
                return hit
    g = np.asarray(gain_of(np.fft.rfftfreq(size, 1.0 / sr)), dtype=np.float64)
    cep = np.fft.irfft(np.log(np.maximum(g, max(float(g.max()), 1e-12) * 1e-5)), size)
    cep[1:size // 2] *= 2.0
    cep[size // 2 + 1:] = 0.0
    ring = np.fft.irfft(np.exp(np.fft.rfft(cep)), size)
    # Short cosine taper on the final 64 samples so truncated tails never click.
    ring[-64:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, 65) / 64)
    ring.flags.writeable = False
    if cache_key is not None:
        with _IR_LOCK:
            _IR_CACHE[ck] = ring
            while len(_IR_CACHE) > 512:
                _IR_CACHE.popitem(last=False)
    return ring


def minphase_filter(x: np.ndarray, gain_of, size: int = 4096, loop: bool = False, sr: int = SR,
                    cache_key=None) -> np.ndarray:
    """Apply a minimum-phase filter (causal: zero pre-ringing on kicks, snares and piano attacks)."""
    ring = minphase_ir(gain_of, size=size, sr=sr, cache_key=cache_key)
    n = x.shape[-1]
    if loop:
        k = min(size, n)
        xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(k, 0)], mode='wrap')
        m = fast_size(xp.shape[-1] + size)
        y = np.fft.irfft(np.fft.rfft(xp, m, axis=-1) * np.fft.rfft(ring, m), m, axis=-1)
        return y[..., k:k + n]
    m = fast_size(n + size)
    return np.fft.irfft(np.fft.rfft(x, m, axis=-1) * np.fft.rfft(ring, m), m, axis=-1)[..., :n]


def lp_gain(f, cut, order=2):
    return 1.0 / np.sqrt(1.0 + (f / cut) ** (2 * order))


def hp_gain(f, cut, order=2):
    r = (f / cut) ** (2 * order)
    return np.sqrt(r / (1.0 + r))


def shelf_gain(f, cut, gain_db, high=True):
    """A first-order-like shelf; `gain_db` is reached well past the corner."""
    r = f ** 2 / (f ** 2 + cut ** 2)
    return 10.0 ** (gain_db * (r if high else 1.0 - r) / 20.0)


def bell_gain(f, centre, gain_db, octaves=1.0):
    return 10.0 ** (gain_db * np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / centre) / (octaves / 2.0)) ** 2) / 20.0)


def lowpass(x, cut, order=2):
    return _fft_apply(x, lambda f: lp_gain(f, cut, order))


def highpass(x, cut, order=2):
    return _fft_apply(x, lambda f: hp_gain(f, cut, order))


def bandpass(x, low, high, order=2):
    return _fft_apply(x, lambda f: hp_gain(f, low, order) * lp_gain(f, high, order))


def split_band(x: np.ndarray, low: float, high: float, order: int = 2, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """Phase-coherent band extraction: returns `(in_band, rest)` such that `in_band + rest == x` exactly."""
    def mask(f):
        g = np.ones_like(f)
        if low > 0:
            g = g * hp_gain(f, low, order) ** 2
        if high > 0 and high < sr * 0.49:
            g = g * lp_gain(f, high, order) ** 2
        return g
    in_band = spectral(x, mask, sr)
    return in_band, x - in_band


def bell(x, centre, gain_db, octaves=1.0):
    return _fft_apply(x, lambda f: bell_gain(f, centre, gain_db, octaves))


def shelf(x, cut, gain_db, high=True):
    return _fft_apply(x, lambda f: shelf_gain(f, cut, gain_db, high))


def sweep(x: np.ndarray, low, high, grain: float = 0.03) -> np.ndarray:
    """A moving band-pass on mono or stereo audio. `low` and `high` are Hz: constants, (start, end) pairs or arrays."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        return np.stack([sweep(ch, low, high, grain) for ch in x])
    n = len(x)
    win = max(256, int(grain * SR) // 2 * 2)
    hop = win // 2
    pad = np.concatenate([np.zeros(hop), x, np.zeros(win)])
    w = np.hanning(win + 1)[:win]
    f = np.fft.rfftfreq(win * 2, 1.0 / SR)

    def at(v, u):
        if np.ndim(v) == 0:
            return float(v)
        if len(v) == 2:
            return float(v[0]) * (float(v[1]) / max(float(v[0]), 1.0)) ** u
        return float(v[min(len(v) - 1, int(u * (len(v) - 1)))])

    out = np.zeros(len(pad) + win * 2)
    for i in range(0, len(pad) - win + 1, hop):
        u = float(np.clip(i / max(n, 1), 0.0, 1.0))
        lo, hi = max(at(low, u), 5.0), min(at(high, u), SR * 0.49)
        gain = (hp_gain(f, lo, 2) if lo > 12.0 else 1.0) * (lp_gain(f, hi, 3) if hi < SR * 0.47 else 1.0)
        out[i:i + win * 2] += np.fft.irfft(np.fft.rfft(pad[i:i + win] * w, win * 2) * gain)
    return out[hop:hop + n]


def noise(n: int, seed: int, low: float = 20.0, high: float = 18000.0, tilt: float = 0.0) -> np.ndarray:
    """Seeded noise in a band with unit RMS. `tilt` is dB per octave (0 white, -3 pink)."""
    m = fast_size(n)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(m))
    f = np.maximum(np.fft.rfftfreq(m, 1.0 / SR), 1.0)
    out = np.fft.irfft(spec * hp_gain(f, low) * lp_gain(f, high) * (f / 1000.0) ** (tilt / 6.02), m)[:n]
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-12)


def shaped_noise(rng, n, low, high, tilt_db_per_oct=-3.0, sr=SR):
    """Circular tilted noise bed."""
    def gain(f):
        f = np.maximum(f, 1.0)
        return (f / 1000.0) ** (tilt_db_per_oct / 6.02) / (1.0 + (low / f) ** 4) / (1.0 + (f / high) ** 4) * (f > 1.0)

    out = spectral(rng.standard_normal(n), gain, sr)
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-12)


def resample(x: np.ndarray, factor: int) -> np.ndarray:
    """Band-limited integer upsampling along the last axis (circular)."""
    n = x.shape[-1]
    if n >= 8192 and fast_size(n) != n:
        y, at = _widen(x, 4096)
        return resample(y, factor)[..., at * factor:(at + n) * factor]
    spec = np.fft.rfft(x, axis=-1)
    out = np.zeros(x.shape[:-1] + (n * factor // 2 + 1,), dtype=complex)
    out[..., :spec.shape[-1]] = spec
    return np.fft.irfft(out, n * factor, axis=-1) * factor


def saturate(x: np.ndarray, drive: float = 2.0, bias: float = 0.0) -> np.ndarray:
    """Overdrive without aliasing: 4x oversampled tanh, unity gain for small signals below drive 1."""
    n = x.shape[-1]
    if n >= 8192 and fast_size(n) != n:
        y, at = _widen(x, 4096)
        return saturate(y, drive, bias)[..., at:at + n]
    up = resample(x, 4)
    y = np.tanh(up * drive + bias) - np.tanh(bias)
    spec = np.fft.rfft(y, axis=-1)[..., :n // 2 + 1] / 4.0
    if n % 2 == 0:
        spec[..., -1] = 0.0
    return np.fft.irfft(spec, n, axis=-1) / np.tanh(max(drive, 1.0))


def tube_saturate(x: np.ndarray, drive: float = 4.0, asym: float = 0.22, sag: float = 0.14) -> np.ndarray:
    """Asymmetric 4x-oversampled tube overdrive with rich even+odd harmonics, DC blocking and subtle sag."""
    n = x.shape[-1]
    if n >= 8192 and fast_size(n) != n:
        y, at = _widen(x, 4096)
        return tube_saturate(y, drive, asym, sag)[..., at:at + n]
    # Subtle power-supply sag: loud attacks compress gain slightly for warm bloom.
    if sag > 0 and n > 256:
        k = -(-n // 64)
        env = np.sqrt(np.mean(np.pad(x ** 2, [(0, 0)] * (x.ndim - 1) + [(0, k * 64 - n)]).reshape(*x.shape[:-1], k, 64), axis=-1))
        if env.ndim == 2:
            env = env.max(axis=0)
        at = (np.arange(k) + 0.5) * 64
        smooth = np.interp(np.arange(n), at, env)
        drive_curve = drive / (1.0 + sag * smooth * 2.5)
    else:
        drive_curve = drive
    driven = x * drive_curve
    up = resample(driven, 4)
    # Asymmetric soft-clipping produces musical 2nd harmonic warmth alongside 3rd harmonic bite.
    y = np.tanh(up + asym * (up * up) / (1.0 + np.abs(up)))
    y = y - np.mean(y, axis=-1, keepdims=True)
    spec = np.fft.rfft(y, axis=-1)[..., :n // 2 + 1] / 4.0
    if n % 2 == 0:
        spec[..., -1] = 0.0
    spec[..., 0] = 0.0
    return np.fft.irfft(spec, n, axis=-1) / np.tanh(max(float(drive), 1.0))


def fade_end(x: np.ndarray, seconds: float = 0.02) -> np.ndarray:
    """Cosine fade over the last `seconds`."""
    k = min(x.shape[-1], max(1, int(SR * seconds)))
    out = x.copy()
    out[..., -k:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, k + 1) / k)
    return out


# ------------------------------------------------------------------------- loudness (ITU-R BS.1770-4)

@lru_cache(maxsize=6)
def _k_curve(size: int, sr: int) -> np.ndarray:
    def biquad(z, b, a):
        return (b[0] + b[1] * z + b[2] * z * z) / (1.0 + a[0] * z + a[1] * z * z)

    k, q = np.tan(np.pi * 1681.974450955533 / sr), 0.7071752369554196
    vh = 10.0 ** (3.999843853973347 / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    head = ([(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
            [2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    k, q = np.tan(np.pi * 38.13547087602444 / sr), 0.5003270373238773
    a0 = 1.0 + k / q + k * k
    low = ([1.0, -2.0, 1.0], [2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])

    z = np.exp(-2j * np.pi * np.linspace(0, 0.5, size))
    return biquad(z, *head) * biquad(z, *low)


def k_weight(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Audio as loudness meters hear it. Pass the result with `weighted=True` to measure it several ways cheaply."""
    x = np.atleast_2d(x)
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    n = x.shape[-1]
    m = 2 * (fast_size(n + sr // 2) // 2 + 1) - 2
    return np.fft.irfft(np.fft.rfft(x, m) * _k_curve(m // 2 + 1, sr), m)[..., :n]


def _blocks(x: np.ndarray, sr: int, window: float, hop: float) -> np.ndarray:
    w, h = int(window * sr), int(hop * sr)
    if x.shape[-1] < w:
        x = np.concatenate([x, np.zeros(x.shape[:-1] + (w - x.shape[-1],))], axis=-1)
    c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x * x, axis=-1)], axis=-1)
    s = np.arange(0, x.shape[-1] - w + 1, h)
    return ((c[:, s + w] - c[:, s]) / w).sum(axis=0)


def _lkfs(power):
    return -0.691 + 10.0 * np.log10(np.maximum(power, 1e-15))


def lufs(x: np.ndarray, sr: int = SR, weighted: bool = False) -> float:
    """Integrated, gated loudness. Mono is measured as it will be heard: on both speakers."""
    p = _blocks(x if weighted else k_weight(x, sr), sr, 0.4, 0.1)
    loud = p[_lkfs(p) > -70.0]
    if not len(loud):
        return -70.0
    gate = _lkfs(np.mean(loud)) - 10.0
    return float(_lkfs(np.mean(loud[_lkfs(loud) > gate])))


def loudness_curve(x: np.ndarray, sr: int = SR, window: float = 3.0, hop: float = 1.0, weighted: bool = False) -> np.ndarray:
    """Short-term loudness (LUFS), one value per `hop` seconds."""
    return _lkfs(_blocks(x if weighted else k_weight(x, sr), sr, window, hop))


def loudness_range(x: np.ndarray, sr: int = SR, weighted: bool = False) -> float:
    c = loudness_curve(x, sr, weighted=weighted)
    c = c[c > -70.0]
    if len(c) < 2:
        return 0.0
    gate = _lkfs(np.mean(10 ** ((c + 0.691) / 10))) - 20.0
    c = c[c > gate]
    return float(np.percentile(c, 95) - np.percentile(c, 10))


def true_peak(x: np.ndarray) -> float:
    """Highest level between the samples too (4x oversampled), in dBFS."""
    return to_db(np.max(np.abs(resample(np.atleast_2d(x), 4))))

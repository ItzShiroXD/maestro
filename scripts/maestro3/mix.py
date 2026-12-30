"""Maestro 3.0 mixing desk, multi-room convolution, band-limited sidechain (dynamic EQ), bus compression
with transient punch, continuous automation, minimum-phase low-cuts, mastering and export.

    mix = Mix(180.0, space='hall')
    mix.bus_space('drums', 'room', size=0.75)           # tight kit room while orchestra sits in the hall
    mix.compress('drums', amount=1.2, punch=0.4)        # bus glue + crisp transient attack
    mix.duck('harmony', by='melody', band=(900, 3500), depth=2.6)   # carve presence pocket, keep bass & air
    mix.automate('harmony', 0.0, 12.0, high_cut=(650, 15000))       # filter sweep build-up
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from .core import is_draft, rng_for
from .dsp import (SR, db, fast_size, hp_gain, loudness_range, lp_gain, lufs, minphase_filter, resample, saturate,
                  shelf_gain, spectral, split_band, sweep, to_db, true_peak)
from .profiles import BANDS, PROFILES, balance

SPACES = {
    'dry':       (0.25, 0.22, 0.15,  2,   2, (12, .8), 150),
    'room':      (0.55, 0.50, 0.35,  6,   6, (28, .7), 140),
    'chamber':   (1.30, 1.20, 0.80, 12,  15, (42, .5), 130),
    'hall':      (2.70, 2.30, 1.30, 24,  40, (75, .35), 120),
    'cathedral': (5.60, 4.60, 2.00, 38,  90, (110, .2), 110),
    'cave':      (3.60, 2.40, 0.70, 30,  25, (130, .55), 80),
    'plate':     (1.90, 1.90, 1.60,  4,   3, (6, .1), 180),
    'open':      (1.60, 1.10, 0.50, 60,  80, (170, .25), 160),
    'void':      (9.00, 7.00, 4.50, 50, 400, (10, .0), 130),
}


def _each(work, items):
    items = list(items)
    if len(items) < 2:
        return [work(x) for x in items]
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(work, items))


def room(space='hall', seed: int = 7, size: float = 1.0, bright: float = 1.0) -> np.ndarray:
    """A stereo impulse response with unit energy. `space` is a name or a tuple like those in SPACES."""
    low, mid, high, pre, build, (spread, early), cut = SPACES[space] if isinstance(space, str) else space
    scale = size * (0.6 if is_draft() else 1.0)
    low, mid, high = low * scale, mid * scale, high * scale * bright
    n = fast_size(int(SR * (max(low, mid) * 1.15 + 0.12)))
    t = np.arange(n) / SR
    f = np.fft.rfftfreq(n, 1 / SR)
    rng = rng_for('room', space, seed)
    edges = np.geomspace(120, 12000, 5 if is_draft() else 7)
    out = np.zeros((2, n))
    for ch in range(2):
        spec = np.fft.rfft(rng.standard_normal(n))
        for i in range(len(edges) + 1):
            g = np.ones_like(f)
            if i:
                g = g * hp_gain(f, edges[i - 1], 2)
            if i < len(edges):
                g = g * lp_gain(f, edges[i], 2)
            u = i / len(edges)
            decay = np.interp(u, [0, 0.45, 1], [low, mid, high])
            out[ch] += np.fft.irfft(spec * g, n) * np.exp(-6.91 * t / max(decay, 0.05)) * (1.0 - 0.45 * u)
    out *= 1 - np.exp(-t / (build / 1000 / 2.5 + 1e-5))
    out /= np.sqrt((out ** 2).sum(axis=1, keepdims=True)) + 1e-12
    if early and spread:
        taps = np.zeros((2, n))
        for ch in range(2):
            for at in np.sort(rng.uniform(0.12, 1.0, 9)):
                taps[ch, int(at * spread / 1000 * SR)] += rng.choice([-1, 1]) * (1.1 - at)
        taps = np.fft.irfft(np.fft.rfft(taps) * lp_gain(f, 5000 * bright, 1), n)
        taps /= np.sqrt((taps ** 2).sum(axis=1, keepdims=True)) + 1e-12
        out = out * np.sqrt(1 - early ** 2) + taps * early
    out = np.fft.irfft(np.fft.rfft(out) * hp_gain(f, cut, 1), n)
    out = np.concatenate([np.zeros((2, int(pre * SR / 1000))), out], axis=1)
    k = int(0.05 * SR)
    out[:, -k:] *= np.linspace(1, 0, k)
    return out / np.sqrt((out ** 2).sum() / 2)


def _follow(level: np.ndarray, attack: float, release: float, loop: bool) -> np.ndarray:
    a, r = (1 - np.exp(-128 / SR / x) for x in (attack, release))
    out, y = np.empty(len(level)), float(level[-1] if loop else 0.0)
    values = level.tolist()
    for _ in range(2 if loop else 1):
        for i, x in enumerate(values):
            y += (a if x > y else r) * (x - y)
            out[i] = y
    return out


def _rms(x: np.ndarray) -> np.ndarray:
    n = x.shape[1]
    k = -(-n // 128)
    p = np.zeros(k * 128)
    p[:n] = (x ** 2).mean(axis=0)
    return np.sqrt(p.reshape(k, 128).mean(axis=1))


def _spread_gain(g: np.ndarray, n: int, loop: bool) -> np.ndarray:
    at = (np.arange(len(g)) + 0.5) * 128
    return np.interp(np.arange(n), at, g, period=n if loop else None)


def _sliding_min(x: np.ndarray, width: int) -> np.ndarray:
    done, out = 1, x
    while done < width:
        step = min(done, width - done)
        out = np.minimum(out, np.roll(out, step))
        done += step
    return out


def peak_curve(x: np.ndarray) -> np.ndarray:
    n = x.shape[1]
    peak = np.maximum(*_each(lambda ch: np.abs(resample(ch, 4)).reshape(n, 4).max(axis=1), x))
    return np.maximum(peak, np.roll(peak, 1))


def limiter_gain(peak: np.ndarray, ceiling: float, look: float = 0.004, release: float = 45.0) -> np.ndarray:
    n = len(peak)
    if peak.max() <= ceiling:
        return np.ones(n)
    need = np.minimum(0.0, 20 * np.log10(ceiling / np.maximum(peak, 1e-9)))
    slope = release / SR
    twice = np.concatenate([need, need])
    climb = slope * np.arange(2 * n)
    held = (np.minimum.accumulate(twice - climb) + climb)[n:]
    w = max(8, int(look * SR))
    ahead = np.roll(_sliding_min(np.minimum(held, 0.0), w), -(w - 1) // 1)
    kernel = np.hanning(w + 2)[1:-1]
    pad = np.concatenate([ahead[-w:], ahead, ahead[:w]])
    m = fast_size(len(pad) + w)
    c = np.fft.irfft(np.fft.rfft(pad, m) * np.fft.rfft(kernel / kernel.sum(), m), m)
    return 10 ** (np.minimum(c[w:w + n], 0.0) / 20)


class Mix:
    """A stereo desk with named buses, per-bus rooms, band-limited sidechain, bus compression & automation."""

    def __init__(self, seconds: float, space='hall', loop: bool = True, tail: float = 0.0, seed: int = 7,
                 size: float = 1.0, sr: int = SR):
        if isinstance(space, int) and not isinstance(space, bool):
            space, sr = 'hall', space
        self.sr, self.loop, self.seed, self.space, self.size = sr, loop, seed, space, size
        self.n = int(round(sr * (seconds + (0 if loop else tail))))
        self.dry: dict[str, np.ndarray] = {}
        self.wet: dict[str, np.ndarray] = {}
        self.far: dict[str, np.ndarray] = {}
        self.gains: dict[str, float] = {}
        self._tones, self._drives, self._ducks, self._widths = {}, {}, [], {}
        self._spaces: dict[str, tuple[str, float, float]] = {}
        self._comps: dict[str, tuple[float, float]] = {}
        self._autos: list[tuple[str, float, float, dict]] = []
        self._echo = (0.375, 0.42, 3200.0)

    # ------------------------------------------------------------------------------------- placing

    def _place(self, desk, bus, sound, start, left, right):
        track = desk.get(bus)
        if track is None:
            track = desk[bus] = np.zeros((2, self.n), dtype=np.float32)
        n, pos, size = self.n, 0, sound.shape[1]
        if self.loop:
            start %= n
        elif start < 0:
            pos, start = -start, 0
        while pos < size and start < n:
            k = min(n - start, size - pos)
            track[0, start:start + k] += sound[0, pos:pos + k] * left
            track[1, start:start + k] += sound[-1, pos:pos + k] * right
            pos, start = pos + k, 0 if self.loop else n

    def add(self, sound, at: float, gain: float = 1.0, pan: float = 0.0, send: float = 0.3, bus: str = 'main',
            echo: float = 0.0) -> None:
        sound = np.atleast_2d(sound)
        angle = (float(np.clip(pan, -1, 1)) + 1) * np.pi / 4
        left, right = np.float32(gain * np.cos(angle)), np.float32(gain * np.sin(angle))
        if sound.shape[0] == 2:
            left, right = np.float32(left * 2 ** 0.5), np.float32(right * 2 ** 0.5)
        start = int(round(at * self.sr))
        self._place(self.dry, bus, sound, start, left, right)
        if send:
            self._place(self.wet, bus, sound, start, left * np.float32(send), right * np.float32(send))
        if echo:
            self._place(self.far, bus, sound, start, left * np.float32(echo), right * np.float32(echo))

    # ------------------------------------------------------------------------------- shaping the buses

    def level(self, bus: str, change_db: float) -> 'Mix':
        self.gains[bus] = self.gains.get(bus, 0.0) + change_db
        return self

    def tone(self, bus: str, low_cut: float = 0, high_cut: float = 0, bells=(), air: float = 0) -> 'Mix':
        self._tones[bus] = (low_cut, high_cut, tuple(bells), air)
        return self

    def drive(self, bus: str, amount: float) -> 'Mix':
        self._drives[bus] = amount
        return self

    def width(self, bus: str, amount: float) -> 'Mix':
        self._widths[bus] = amount
        return self

    def bus_space(self, bus: str, space: str, size: float = 1.0, bright: float = 1.0) -> 'Mix':
        """Give a specific bus its own room (e.g. tight `'room'` or `'plate'` on drums while orchestra sits in `'hall'`)."""
        self._spaces[bus] = (space, size, bright)
        return self

    def compress(self, bus: str, amount: float = 1.0, punch: float = 0.0) -> 'Mix':
        """Bus glue compression (`amount` 0..2) plus optional transient `punch` (0..1) for crisp drums & bass."""
        self._comps[bus] = (float(amount), float(punch))
        return self

    def duck(self, bus: str, by: str = 'drums', depth: float = 3.0, release: float = 0.18,
             band: tuple[float, float] | None = None) -> 'Mix':
        """Dip `bus` by up to `depth` dB whenever `by` is loud. With `band=(lo, hi)`, only that frequency range
        is carved (dynamic EQ: e.g. `band=(900, 3500)` under melody, or `band=(20, 160)` of bass under kick)."""
        self._ducks.append((bus, by, depth, release, band))
        return self

    def automate(self, bus: str, start_s: float, end_s: float, *, high_cut=None, low_cut=None,
                 level=None, width=None) -> 'Mix':
        """Smoothly ramp a bus parameter across `[start_s, end_s]` seconds."""
        self._autos.append((bus, float(start_s), float(end_s), {
            k: v for k, v in (('high_cut', high_cut), ('low_cut', low_cut), ('level', level), ('width', width))
            if v is not None}))
        return self

    def echo(self, seconds: float, feedback: float = 0.42, tone: float = 3200.0) -> 'Mix':
        self._echo = (seconds, feedback, tone)
        return self

    def _convolve(self, x, ir):
        k = ir.shape[1] if self.loop else 0
        if k:
            x = np.pad(x, ((0, 0), (k, 0)), mode='wrap')
        m = fast_size(x.shape[1] + ir.shape[1])
        return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:, k:k + self.n]

    def _echoes(self, x):
        seconds, feedback, tone = self._echo
        mono = lp_filter(x.mean(axis=0), tone)
        out, step, k = np.zeros((2, self.n)), int(seconds * self.sr), 1
        while feedback ** (k - 1) > 0.02 and (self.loop or k * step < self.n):
            shifted = np.roll(mono, k * step)
            if not self.loop:
                shifted[:k * step] = 0
            out[k % 2] += shifted * feedback ** (k - 1)
            out[1 - k % 2] += 0.25 * shifted * feedback ** (k - 1)
            k += 1
        return out

    def _apply_compress(self, x: np.ndarray, amount: float, punch: float) -> np.ndarray:
        r = _rms(x)
        if r.max() < 1e-8:
            return x
        y = x
        if punch > 0:
            fast = _follow(r, 0.002, 0.035, self.loop)
            slow = _follow(r, 0.028, 0.140, self.loop)
            trans = np.clip((fast - slow) / (slow + 1e-6), 0.0, 1.5)
            lift = _spread_gain(1.0 + 0.55 * punch * trans, self.n, self.loop)
            y = y * lift
        if amount > 0:
            lvl = 20 * np.log10(np.maximum(_follow(_rms(y), 0.012, 0.14, self.loop), 1e-7))
            knee = np.percentile(lvl, 68) - 1.5
            cut = -np.maximum(lvl - knee, 0.0) * (1.0 - 1.0 / (1.0 + 0.7 * amount))
            g = _spread_gain(10 ** (cut / 20), self.n, self.loop)
            # Makeup to keep RMS unchanged so bus level balance stays predictable.
            pre_rms = np.sqrt(np.mean(y ** 2)) + 1e-12
            y = y * g
            y *= pre_rms / (np.sqrt(np.mean(y ** 2)) + 1e-12)
        return y

    def _apply_automations(self, bus: str, x: np.ndarray) -> np.ndarray:
        relevant = [(a, b, kw) for name, a, b, kw in self._autos if name == bus]
        if not relevant:
            return x
        y = x.copy()
        xfade = int(0.06 * self.sr)
        for start_s, end_s, kw in relevant:
            i0 = max(0, int(round(start_s * self.sr)))
            i1 = min(self.n, int(round(end_s * self.sr)))
            if i1 <= i0 + 64:
                continue
            seg = y[:, i0:i1].copy()
            L = seg.shape[1]
            u = np.linspace(0.0, 1.0, L)
            if 'high_cut' in kw or 'low_cut' in kw:
                lo = kw.get('low_cut', 10.0)
                hi = kw.get('high_cut', self.sr * 0.48)
                seg = sweep(seg, lo, hi, grain=0.032)
            if 'width' in kw:
                w0, w1 = kw['width'] if isinstance(kw['width'], (tuple, list)) else (kw['width'], kw['width'])
                wc = w0 + (w1 - w0) * u
                m, s = (seg[0] + seg[1]) / 2, (seg[0] - seg[1]) / 2 * wc
                seg = np.stack([m + s, m - s])
            if 'level' in kw:
                d0, d1 = kw['level'] if isinstance(kw['level'], (tuple, list)) else (kw['level'], kw['level'])
                seg = seg * 10 ** ((d0 + (d1 - d0) * u) / 20.0)
            # Smooth boundary crossfade so filter/level automation never clicks at section seams.
            k = min(xfade, L // 4)
            if k > 1:
                w = np.ones(L)
                fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
                w[:k] = fade
                w[-k:] = fade[::-1]
                y[:, i0:i1] = y[:, i0:i1] * (1.0 - w) + seg * w
            else:
                y[:, i0:i1] = seg
        return y

    def buses(self, dry: bool = False) -> dict[str, np.ndarray]:
        """Every bus with its own room, echo, drive, compression, tone, automation and band-limited ducking."""
        default_ir = room(self.space, self.seed, self.size) if self.space and not dry else None
        room_cache: dict[tuple, np.ndarray] = {}

        def ir_for(bus):
            if dry:
                return None
            if bus in self._spaces:
                sp, sz, br = self._spaces[bus]
                if not sp:
                    return None
                key = (sp, round(sz, 3), round(br, 3))
                if key not in room_cache:
                    room_cache[key] = room(sp, self.seed + 13, sz, br)
                return room_cache[key]
            return default_ir

        def process(bus):
            x = self.dry[bus].astype(np.float64)
            wet = self.wet[bus].astype(np.float64) if bus in self.wet else None
            if bus in self.far:
                rep = self._echoes(self.far[bus].astype(np.float64))
                x += rep
                wet = 0.35 * rep if wet is None else wet + 0.35 * rep
            if self._drives.get(bus):
                ref = np.sqrt(np.mean(x ** 2)) * 5 + 1e-9
                a = self._drives[bus]
                x = saturate(x / ref, a) * ref * np.tanh(max(a, 1.0)) / max(a, 1e-3)
            if bus in self._comps:
                x = self._apply_compress(x, *self._comps[bus])
            ir = ir_for(bus)
            if ir is not None and wet is not None:
                x += self._convolve(wet, ir)
            if bus in self._tones:
                lo, hi, bells, air = self._tones[bus]
                # Use causal minimum-phase HPF when cutting lows so sharp transients never pre-ring.
                if lo:
                    x = minphase_filter(x, lambda f: hp_gain(f, lo, 2), size=2048, loop=self.loop,
                                        cache_key=('bus_hp', round(lo, 1)))
                if hi or bells or air:
                    x = spectral(x, partial(_curve, 0, hi, bells, air))
            if bus in self._widths:
                m, s = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2 * self._widths[bus]
                x = np.stack([m + s, m - s])
            x = self._apply_automations(bus, x)
            return x * db(self.gains.get(bus, 0.0))

        out = dict(zip(self.dry, _each(process, self.dry)))
        for bus, by, depth, release, band in self._ducks:
            if bus in out and by in out:
                key = _rms(out[by])
                loud = np.percentile(key, 95) + 1e-9
                env = np.clip(_follow(np.minimum(key / loud, 1.0), 0.004, release, self.loop), 0, 1)
                gain = _spread_gain(db(-depth) ** env, self.n, self.loop)
                if band:
                    in_b, rest = split_band(out[bus], band[0], band[1], sr=self.sr)
                    out[bus] = rest + in_b * gain
                else:
                    out[bus] = out[bus] * gain
        return out

    # ----------------------------------------------------------------------------------- mastering

    def master(self, lufs: float | None = None, profile: str | None = 'explore', peak: float = -1.5,
               tone: float = 0.7, glue: float | None = None, mono_below: float = 110.0, low_cut: float = 28.0,
               bells=(), air: float = 0.0, fade: float = 0.0, keep_stems: bool = True) -> 'Master':
        p = PROFILES.get(profile) if isinstance(profile, str) else profile
        glue = glue if glue is not None else (p.glue if p else 0.6)
        target = lufs if lufs is not None else (p.lufs if p else -16.0)
        stems = self.buses()
        if not stems:
            raise ValueError('nothing has been added to the mix')
        mixed = sum(stems.values())
        moves = np.zeros(len(BANDS))
        if p and tone:
            now = balance(spectral(mixed, lambda f: _curve(low_cut, 0, (), 0, f)))
            off = np.array(p.bands) - now
            moves = np.sign(off) * np.clip((np.abs(off) - p.slack) * tone, 0, 5.0)
            moves = np.minimum(moves, [3, 4, 4, 4, 4, 4, 5, 5, 4])
            moves -= np.average(moves, weights=10 ** (now / 10))

        def desk(f):
            eq = _curve(0, 0, bells, air, f) * 10 ** (_smooth_curve(f, moves) / 20)
            return np.stack([eq, eq * hp_gain(f, mono_below, 1) if mono_below else eq])

        def linear(x):
            if low_cut:
                x = minphase_filter(x, lambda f: hp_gain(f, low_cut, 2), size=4096, loop=self.loop,
                                    cache_key=('mst_hp', round(low_cut, 1)))
            m, s = spectral(np.stack([x[0] + x[1], x[0] - x[1]]) / 2, desk)
            return np.stack([m + s, m - s])

        mixed = linear(mixed)
        gain = np.ones(self.n)
        squeeze = 0.0
        if glue:
            level = 20 * np.log10(np.maximum(_follow(_rms(mixed), 0.02, 0.25, self.loop), 1e-7))
            knee = np.percentile(level, 70) - 1.0
            cut = -np.maximum(level - knee, 0) * (1 - 1 / (1 + 0.6 * glue))
            gain = _spread_gain(10 ** (cut / 20), self.n, self.loop)
            squeeze = float(-cut.min())
        if fade:
            k = min(self.n, int(fade * self.sr))
            gain[-k:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, k + 1) / k)
        mixed *= gain
        peaks, push, limit = peak_curve(mixed), db(target - _lufs(mixed)), np.ones(self.n)
        ceiling = db(peak - 0.05)
        for _ in range(4):
            limit = limiter_gain(peaks * push, ceiling)
            miss = target - _lufs(mixed * (push * limit))
            if abs(miss) < 0.1:
                break
            push *= db(np.clip(miss, -6, 6))
        held = float(abs(20 * np.log10(limit.min())))
        audio = mixed * (push * limit)
        gain = gain * push * limit
        parts = {}
        if keep_stems and not is_draft():
            parts = dict(zip(stems, _each(lambda x: (linear(x) * gain).astype(np.float32), stems.values())))
        report = {'seconds': self.n / self.sr, 'lufs': _lufs(audio), 'range': loudness_range(audio),
                  'true_peak': true_peak(audio), 'limiting': held, 'glue': squeeze,
                  'eq_moves': [round(float(m), 1) for m in moves], 'loop': self.loop}
        return Master(audio, parts, report, self.loop)


_lufs = lufs


def metrics(stereo: np.ndarray, sr: int = SR) -> dict[str, float]:
    x = _frames(stereo).T
    return {'duration_s': x.shape[1] / sr, 'rms_db': to_db(np.sqrt(np.mean(x ** 2))), 'peak_db': to_db(np.abs(x).max()),
            'seam': float(np.abs(x[:, 0] - x[:, -1]).max()), 'lufs': lufs(x, sr), 'true_peak_db': true_peak(x)}


def lp_filter(x, cut):
    return spectral(x, lambda f: lp_gain(f, cut, 2))


def _curve(low, high, bells, air, f):
    g = np.ones_like(f)
    if low:
        g = g * hp_gain(f, low, 2)
    if high:
        g = g * lp_gain(f, high, 2)
    for c, d, o in bells:
        g = g * 10 ** (d * np.exp(-0.5 * (np.log2(np.maximum(f, 1) / c) / (o / 2)) ** 2) / 20)
    return g * shelf_gain(f, 6000, air) if air else g


def _smooth_curve(f, moves):
    centres = np.log2([np.sqrt(max(a, 30) * b) for a, b in BANDS])
    grid = np.linspace(centres[0], centres[-1], 200)
    y = np.interp(grid, centres, moves)
    k = np.hanning(25)
    y = np.convolve(np.pad(y, 12, mode='edge'), k / k.sum(), 'valid')
    return np.interp(np.log2(np.maximum(f, 1)), grid, y)


# --------------------------------------------------------------------------------------------- results

class Master:
    """A finished piece: `.audio` (2, n), `.stems`, `.report`, and `.save()`."""

    def __init__(self, audio, stems, report, loop=True, loop_start: int = 0, tags=None, sections=None):
        self.audio, self.stems, self.report, self.loop, self.loop_start = audio, stems, report, loop, loop_start
        self.tags, self.sections = tags or {}, sections or []

    def __str__(self):
        r = self.report
        return (f"{r['seconds']:.2f} s | {r['lufs']:.1f} LUFS | range {r['range']:.1f} LU | "
                f"true peak {r['true_peak']:.1f} dBTP | limiter {r['limiting']:.1f} dB | glue {r['glue']:.1f} dB")

    def save(self, path, ogg=False, stems=False, info=True, quality: int = 6, bits: int = 16) -> Path:
        path = Path(path).with_suffix('.wav')
        end = self.audio.shape[1]
        loop = (self.loop_start, end) if self.loop else None
        write_wav(path, self.audio, loop=loop, bits=bits)
        tags = dict(self.tags)
        if loop:
            tags.update(LOOPSTART=loop[0], LOOPLENGTH=loop[1] - loop[0])
        if ogg:
            encode_audio(path, (Path(ogg) if isinstance(ogg, (str, Path)) else path).with_suffix('.ogg'), quality, tags)
        if stems:
            folder = Path(stems) if isinstance(stems, (str, Path)) else path.parent / f'{path.stem}_stems'
            for name, x in self.stems.items():
                write_wav(folder / f'{path.stem}_{name}.wav', x, loop=loop, bits=bits)
        if info:
            data = {'title': self.tags.get('title', path.stem), 'sample_rate': SR, 'samples': end,
                    'loop': bool(self.loop), 'loop_start_sample': self.loop_start,
                    'loop_start_seconds': self.loop_start / SR, 'sections': self.sections,
                    'stems': sorted(self.stems) if stems else [],
                    **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in self.report.items()}}
            path.with_suffix('.json').write_text(json.dumps(data, indent=1), encoding='utf-8')
        return path


def _frames(x) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        return np.stack([x, x], axis=1)
    return x.T if x.shape[0] in (1, 2) and x.shape[1] > 2 else x


def write_wav(path, audio, sr: int = SR, loop: tuple[int, int] | None = None, bits: int = 16) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = _frames(audio).astype(np.float64)
    full = 2 ** (bits - 1) - 1
    dither = np.random.default_rng(1).triangular(-1, 0, 1, x.shape) if bits == 16 else 0.0
    q = np.clip(np.round(x * full + dither * (np.abs(x).max(axis=1, keepdims=True) > 0)), -full - 1, full)
    if bits == 16:
        raw = q.astype('<i2').tobytes()
    else:
        raw = q.astype('<i4').reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(bits // 8)
        w.setframerate(sr)
        w.writeframes(raw)
    if loop:
        chunk = struct.pack('<4sI9I6I', b'smpl', 60, 0, 0, int(1e9 / sr), 60, 0, 0, 0, 1, 0,
                            0, 0, loop[0], loop[1] - 1, 0, 0)
        with open(path, 'r+b') as h:
            h.seek(0, 2)
            if h.tell() % 2:
                h.write(b'\0')
            h.write(chunk)
            size = h.tell() - 8
            h.seek(4)
            h.write(struct.pack('<I', size))
    return path


def encode_audio(wav_path, out_path, quality: int = 6, tags: dict | None = None) -> Path:
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError('ffmpeg not found on PATH; install FFmpeg or deliver the WAV masters.')
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    codec = {'.ogg': ['-c:a', 'libvorbis', '-q:a', str(quality)],
             '.mp3': ['-c:a', 'libmp3lame', '-q:a', str(max(0, min(9, 9 - quality)))],
             '.flac': ['-c:a', 'flac']}.get(out_path.suffix.lower())
    if codec is None:
        raise ValueError(f'unsupported format: {out_path.suffix}')
    meta = [y for k, v in (tags or {}).items() for y in ('-metadata', f'{k}={v}')]
    subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i', str(wav_path), '-map_metadata', '-1', *codec, *meta,
                    '-fflags', '+bitexact', '-flags:a', '+bitexact', str(out_path)], check=True)
    return out_path

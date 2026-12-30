"""Measure a finished track or effect, extract a structural reference blueprint (zero melody copying),
list what stands out, draw spectrograms, and compare two versions at equal loudness.
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np

from .dsp import SR, db, fast_size, highpass, k_weight, loudness_curve, loudness_range, lufs, to_db, true_peak
from .profiles import BAND_NAMES, BANDS, PROFILES, balance

BLOCK, HOP = 4096, 1024


# ------------------------------------------------------------------------------------------------ reading

def load(path) -> tuple[np.ndarray, int, tuple[int, int] | None]:
    """Any audio file -> (stereo (2, n), sample rate, loop (start, end) if the file carries one)."""
    path = Path(path)
    if path.suffix.lower() == '.wav':
        try:
            return _read_wav(path)
        except ValueError:
            pass
    if not shutil.which('ffmpeg'):
        raise RuntimeError(f'ffmpeg is needed to read {path.name}')
    info = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)],
                                     capture_output=True, check=True).stdout.decode('utf-8', 'replace'))
    stream = next(s for s in info['streams'] if s.get('codec_type') == 'audio')
    sr = int(stream['sample_rate'])
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:a:0', '-ac', '2', '-f', 'f32le', '-'], capture_output=True,
                         check=True).stdout
    x = np.frombuffer(raw, '<f4').reshape(-1, 2).T.astype(np.float64)
    tags = {k.upper(): v for part in (info.get('format', {}), stream) for k, v in part.get('tags', {}).items()}
    loop = None
    if str(tags.get('LOOPSTART', '')).isdigit():
        start = int(tags['LOOPSTART'])
        loop = (start, start + int(tags.get('LOOPLENGTH') or x.shape[1] - start))
    return x, sr, loop


def _read_wav(path):
    data = path.read_bytes()
    if data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError('not a WAV file')
    at, fmt, audio, loop = 12, None, None, None
    while at + 8 <= len(data):
        name, size = data[at:at + 4], struct.unpack('<I', data[at + 4:at + 8])[0]
        body = data[at + 8:at + 8 + size]
        if name == b'fmt ':
            fmt = struct.unpack('<HHIIHH', body[:16])
            if fmt[0] == 0xFFFE:
                fmt = (struct.unpack('<H', body[24:26])[0],) + fmt[1:]
        elif name == b'data':
            audio = body
        elif name == b'smpl' and size >= 60 and struct.unpack('<I', body[28:32])[0]:
            start, end = struct.unpack('<II', body[44:52])
            loop = (start, end + 1)
        at += 8 + size + (size & 1)
    if fmt is None or audio is None:
        raise ValueError('incomplete WAV file')
    kind, channels, sr, _, _, bits = fmt
    if kind == 1 and bits == 16:
        x = np.frombuffer(audio, '<i2') / 32768.0
    elif kind == 1 and bits == 24:
        b = np.frombuffer(audio, np.uint8)[:len(audio) // 3 * 3].reshape(-1, 3).astype(np.int32)
        x = (((b[:, 0] | b[:, 1] << 8 | b[:, 2] << 16) ^ 0x800000) - 0x800000) / 8388608.0
    elif kind == 3 and bits == 32:
        x = np.frombuffer(audio, '<f4').astype(np.float64)
    else:
        raise ValueError(f'{bits}-bit WAV of kind {kind}')
    x = x[:len(x) // channels * channels].reshape(-1, channels).T
    return (np.repeat(x, 2, axis=0) if channels == 1 else x[:2]).astype(np.float64), sr, loop


# ---------------------------------------------------------------------------------------------- measuring

def _spectra(mono, hop=HOP):
    pad = np.pad(mono, (BLOCK // 2, BLOCK))
    count = max(1, len(mono) // hop)
    window = np.hanning(BLOCK).astype(np.float32)
    out = np.empty((count, BLOCK // 2 + 1), np.float32)
    for a in range(0, count, 512):
        rows = np.stack([pad[i * hop:i * hop + BLOCK] for i in range(a, min(count, a + 512))]).astype(np.float32)
        out[a:a + len(rows)] = np.abs(np.fft.rfft(rows * window, axis=1)) ** 2
    return out


def _tones(power, sr, bands=36):
    f = np.fft.rfftfreq(BLOCK, 1 / sr)
    edges = np.geomspace(50, min(15000, sr / 2.1), bands + 1)
    out = []
    for a, b in zip(edges, edges[1:]):
        pick = (f >= a) & (f < b)
        out.append(power[:, pick].sum(axis=1) if pick.any() else power[:, np.abs(f - np.sqrt(a * b)).argmin()])
    x = np.stack(out, axis=1)
    return 10 * np.log10(x + x.max() * 1e-6 + 1e-20)


def _flat_tops(x) -> int:
    top = np.abs(x).max()
    if top < 0.2:
        return 0
    total = 0
    for ch in x:
        for side in (ch, -ch):
            stuck = side >= top * 0.9997
            edge = np.flatnonzero(np.diff(np.concatenate([[0], stuck.astype(np.int8), [0]])))
            runs = edge[1::2] - edge[::2]
            total += int(runs[runs >= 3].sum())
    return total


def _seam(x, sr, loop):
    a, b = loop
    span = min(int(0.5 * sr), (b - a) // 4)
    joined = np.concatenate([x[:, b - span:b], x[:, a:a + span]], axis=1)
    step = np.abs(np.diff(joined, axis=1)).max(axis=0)
    jump, usual = float(step[span - 1]), float(np.percentile(np.delete(step, span - 1), 99)) + 1e-9

    def level(z):
        return to_db(np.sqrt(np.mean(z ** 2)) + 1e-9)
    k = int(0.05 * sr)
    dip = level(joined[:, span - k:span + k]) - max(level(joined[:, :span - k]), level(joined[:, span + k:]))
    return {'jump': jump, 'jump_ratio': jump / usual, 'gap_db': round(float(dip), 1)}


def _repeats(tones, rate, seconds=4.0):
    f = tones[::max(1, int(rate / 5))]
    w = int(seconds * 5)
    n = len(f)
    if n < 3 * w:
        return None
    f = np.maximum(f, f.max() - 60).astype(np.float32)
    again = np.zeros(n, bool)
    for lag in range(w, n - w):
        d = np.abs(f[lag:] - f[:-lag]).mean(axis=1)
        c = np.concatenate([[0], np.cumsum(d)])
        for i in np.flatnonzero((c[w:] - c[:-w]) / w < 0.9):
            again[lag + i:lag + i + w] = True
    return float(again.mean())


def measure(x, sr: int = SR, loop=None, role: str | None = None) -> dict:
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    n = x.shape[1]
    top = np.abs(x).max() + 1e-12
    out = {'seconds': n / sr, 'sample_rate': sr, 'role': role, 'peak': to_db(top), 'true_peak': true_peak(x),
           'rms': to_db(np.sqrt(np.mean(x ** 2)) + 1e-12), 'clipped_samples': _flat_tops(x),
           'bands': [round(float(b), 1) for b in balance(x, sr)]}
    mono = x.mean(axis=0)
    power = _spectra(mono)
    f = np.fft.rfftfreq(BLOCK, 1 / sr)
    total = power.sum(axis=0)
    out['centroid'] = float((f * total).sum() / (total.sum() + 1e-20))
    out['mono_loss'] = round(to_db(np.sqrt(np.mean(mono ** 2)) + 1e-12) - out['rms'], 1)
    if role == 'sfx' or (role is None and n < 6 * sr):
        env = np.abs(x).max(axis=0)
        first = np.flatnonzero(env > top * db(-50))
        strong = np.flatnonzero(env > top * db(-20))
        last = np.flatnonzero(env > top * db(-50))
        block = int(0.4 * sr)
        pad = np.pad(x, ((0, 0), (block, block)))
        out |= {'role': 'sfx', 'loudness': float(loudness_curve(pad, sr, 0.4, 0.05).max()),
                'silence_before_ms': 1000 * first[0] / sr, 'attack_ms': 1000 * (strong[0] - first[0]) / sr,
                'silence_after_ms': 1000 * (n - 1 - last[-1]) / sr,
                'start_step': float(np.abs(x[:, 0]).max() / top), 'end_step': float(np.abs(x[:, -1]).max() / top)}
        return out
    kw = k_weight(x, sr)
    curve = loudness_curve(kw, sr, 3.0, 1.0, weighted=True)
    parts = np.array_split(np.arange(n), max(2, min(12, round(n / sr / 8))))
    tones = _tones(power, sr)
    rise = np.maximum(np.diff(tones, axis=0), 0).mean(axis=1)
    peaks = (rise[1:-1] > rise[:-2]) & (rise[1:-1] >= rise[2:]) & (rise[1:-1] > max(1.2, 1.5 * np.median(rise)))
    out |= {'lufs': lufs(kw, sr, True), 'range': loudness_range(kw, sr, True), 'crest': to_db(top) - out['rms'],
            'sections': [round(float(lufs(kw[:, p], sr, True)), 1) for p in parts], 'quietest': float(np.min(curve)) if len(curve) else None,
            'attacks_per_second': float(peaks.sum() / (n / sr)), 'repeats': _repeats(tones, sr / HOP),
            'small_speaker_loss': round(float(lufs(highpass(kw, 220, 2), sr, True) - lufs(kw, sr, True)), 1),
            'loop': list(loop) if loop else None}
    out['seam'] = _seam(x, sr, loop or (0, n))
    return out


# -------------------------------------------------------------------------------------- structural blueprint

def blueprint(x, sr: int = SR, slice_s: float = 10.0) -> dict:
    """Extract a structural pacing & spectral-energy blueprint from a reference track (zero melody/note copying).

    Measures loudness arc, attack density, brightness centroid, and stereo width per `slice_s` window so a
    composer can design an original multi-movement arrangement with comparable pacing and contrast.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    n = x.shape[1]
    secs = n / sr
    kw = k_weight(x, sr)
    win = max(1, int(slice_s * sr))
    slices = []
    f = np.fft.rfftfreq(BLOCK, 1 / sr)
    for start in range(0, n, win):
        end = min(n, start + win)
        if end - start < sr:
            continue
        seg = x[:, start:end]
        seg_kw = kw[:, start:end]
        mono = seg.mean(axis=0)
        side = (seg[0] - seg[1]) * 0.5
        mid = (seg[0] + seg[1]) * 0.5
        width = float(np.sqrt(np.mean(side ** 2)) / (np.sqrt(np.mean(mid ** 2)) + 1e-12))
        power = _spectra(mono)
        tot = power.sum(axis=0)
        cent = float((f * tot).sum() / (tot.sum() + 1e-20))
        tones = _tones(power, sr)
        rise = np.maximum(np.diff(tones, axis=0), 0).mean(axis=1)
        pks = (rise[1:-1] > rise[:-2]) & (rise[1:-1] >= rise[2:]) & (rise[1:-1] > max(1.1, 1.45 * np.median(rise)))
        slices.append({
            'at_s': round(start / sr, 1),
            'lufs': round(float(lufs(seg_kw, sr, True)), 1),
            'attacks_s': round(float(pks.sum() / ((end - start) / sr)), 1),
            'centroid_hz': int(round(cent)),
            'width': round(width, 2),
        })
    overall_lufs = round(float(lufs(kw, sr, True)), 1)
    lra = round(float(loudness_range(kw, sr, True)), 1)
    bands = [round(float(b), 1) for b in balance(x, sr)]
    return {
        'seconds': round(secs, 1),
        'lufs': overall_lufs,
        'range': lra,
        'bands': dict(zip(BAND_NAMES, bands)),
        'slices': slices,
    }


def format_blueprint(bp: dict) -> str:
    rows = [
        f"Structural blueprint | {bp['seconds']:.1f} s | {bp['lufs']:.1f} LUFS | range {bp['range']:.1f} LU",
        "Bands (dB rel): " + "  ".join(f"{k}:{v:+.1f}" for k, v in bp['bands'].items()),
        "  time    LUFS   att/s  bright   width  energy",
    ]
    if bp['slices']:
        lo = min(s['lufs'] for s in bp['slices'])
        hi = max(s['lufs'] for s in bp['slices'])
        span = max(hi - lo, 1.0)
        for s in bp['slices']:
            bars = '#' * max(1, int(round((s['lufs'] - lo) / span * 20)))
            rows.append(f"  {s['at_s']:5.0f}s  {s['lufs']:5.1f}  {s['attacks_s']:5.1f}  {s['centroid_hz']:5d}Hz  {s['width']:5.2f}  {bars}")
    return '\n'.join(rows)


# ------------------------------------------------------------------------------------------ in plain words

def notes(m: dict) -> list[str]:
    say = []
    if m['clipped_samples']:
        say.append(f"{m['clipped_samples']} samples are flat-topped (hard clipping): lower the level into the limiter; never re-normalise after it.")
    if m['true_peak'] > -0.8:
        say.append(f"true peak {m['true_peak']:.1f} dBTP: OGG and MP3 encoding can push this over full scale. Master the WAV to -1.5.")
    if m['mono_loss'] < -4.5:
        say.append(f"loses {-m['mono_loss']:.1f} dB when played in mono: narrow the widest part (`width`) or its low end.")
    if m['role'] == 'sfx':
        if m['silence_before_ms'] > 8:
            say.append(f"{m['silence_before_ms']:.0f} ms of silence before the sound: trim it, or the action will feel late.")
        if m['start_step'] > 0.05 or m['end_step'] > 0.01:
            say.append('starts or ends away from zero: fade the first 1 ms and the last 20 ms or it will click.')
        if m['silence_after_ms'] > 250:
            say.append(f"{m['silence_after_ms']:.0f} ms of silence after the sound: trim it so voices free up sooner.")
        return say
    p = PROFILES.get(m['role'] or '')
    if p:
        off = m['lufs'] - p.lufs
        if abs(off) > 2:
            say.append(f"{abs(off):.1f} LU {'louder' if off > 0 else 'quieter'} than usual for {m['role']} ({p.lufs:.0f} LUFS).")
        if m['range'] < p.range[0] - 0.5:
            say.append(f"loudness range {m['range']:.1f} LU is flat for {m['role']}: give the form quieter and louder sections (`dynamics`), or drop parts out.")
        if m['range'] > p.range[1] + 1:
            say.append(f"loudness range {m['range']:.1f} LU is wide for {m['role']}: the quiet sections may vanish under effects.")
        for name, have, want in zip(BAND_NAMES, m['bands'], p.bands):
            if abs(have - want) > p.slack + 2 and max(have, want) > -34:
                low, high = BANDS[BAND_NAMES.index(name)]
                say.append(f"{name} ({low}-{high} Hz) is {abs(have - want):.0f} dB {'above' if have > want else 'below'} a typical {m['role']} track.")
    if m['small_speaker_loss'] < -7:
        say.append(f"drops {-m['small_speaker_loss']:.0f} LU without the bass: on a laptop or handheld this will sound thin. Double the bass an octave up.")
    s = m['seam']
    if s['jump_ratio'] > 2.5 and s['jump'] > 0.01:
        say.append(f"the loop point jumps {s['jump_ratio']:.1f}x more than the music around it: expect a click.")
    if s['gap_db'] < -9 and m['loop']:
        say.append(f"a {-s['gap_db']:.0f} dB hole at the loop point: let the last bar's tails ring into the first.")
    if m['repeats'] is not None and m['repeats'] > 0.55:
        say.append(f"{100 * m['repeats']:.0f}% repeats an earlier passage almost exactly: vary the melody, the voicing or the drums on the way back.")
    spread = max(m['sections']) - min(m['sections'])
    if spread < 1.5 and m['seconds'] > 40 and m['role'] not in ('ambient', 'battle', 'boss', 'raid'):
        say.append('every section is equally loud: the piece has no arc.')
    return say


def table(m: dict) -> str:
    if m['role'] == 'sfx':
        return (f"{m['seconds']:.2f} s | loudest {m['loudness']:.1f} LUFS | true peak {m['true_peak']:.1f} dBTP | attack {m['attack_ms']:.0f} ms | "
                f"centre {m['centroid']:.0f} Hz | mono {m['mono_loss']:+.1f} dB")
    p = PROFILES.get(m['role'] or '')
    rows = [f"{m['seconds']:.1f} s | {m['lufs']:.1f} LUFS | range {m['range']:.1f} LU | true peak {m['true_peak']:.1f} dBTP | "
            f"{m['attacks_per_second']:.1f} attacks/s | mono {m['mono_loss']:+.1f} dB | repeats {100 * (m['repeats'] or 0):.0f}%",
            'sections  ' + ' '.join(f'{s:.1f}' for s in m['sections']) + ' LUFS',
            'loop      ' + (f"{m['loop'][0]} to {m['loop'][1]}, " if m['loop'] else 'whole file, ')
            + f"jump {m['seam']['jump_ratio']:.2f}x the usual movement"]
    for name, have, (low, high), want in zip(BAND_NAMES, m['bands'], BANDS, p.bands if p else [None] * 9):
        bar = '#' * max(0, int((have + 42) / 1.5))
        rows.append(f"{name:10}{low:>6}-{high:<6} {have:6.1f} dB {'' if want is None else f'({want:5.1f}, {have - want:+5.1f})'} {bar}")
    return '\n'.join(rows)


# ------------------------------------------------------------------------------------------------ pictures

_MAP = np.array([(8, 6, 20), (40, 17, 72), (94, 33, 118), (156, 46, 98), (214, 74, 60), (246, 138, 42), (252, 205, 90), (255, 255, 220)], float)


def _paint(v):
    v = np.clip(v, 0, 1) * (len(_MAP) - 1)
    i = np.minimum(v.astype(int), len(_MAP) - 2)
    return (_MAP[i] + (_MAP[i + 1] - _MAP[i]) * (v - i)[..., None]).astype(np.uint8)


def _write_png(path, rgb):
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], axis=1).tobytes()

    def chunk(name, body):
        return struct.pack('>I', len(body)) + name + body + struct.pack('>I', zlib.crc32(name + body))
    Path(path).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                           + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


def _panel(x, sr, m, title, width=1180):
    n = x.shape[1]
    tall, low, left, right = 300, 90, 54, 210
    plot = width - left - right
    hop = max(64, n // plot)
    power = _spectra(x.mean(axis=0), hop)
    f = np.fft.rfftfreq(BLOCK, 1 / sr)
    freqs = np.geomspace(16000, 40, tall)
    col = np.linspace(0, len(power) - 1, plot).astype(int)
    level = 10 * np.log10(power[col] + 1e-12)
    pos = np.interp(freqs, f, np.arange(len(f)))
    i = np.minimum(pos.astype(int), len(f) - 2)
    img = level[:, i] + (level[:, i + 1] - level[:, i]) * (pos - i)
    img = img + 3.0 * np.log2(freqs / 1000)[None]
    top = np.percentile(img, 99.8)
    out = np.full((tall + low + 58, width, 3), 18, np.uint8)
    out[28:28 + tall, left:left + plot] = _paint((img.T - top + 72) / 72)
    text = [(8, 8, title, (240, 240, 240))]
    for hz_ in (100, 300, 1000, 3000, 10000):
        y = 28 + int(np.abs(freqs - hz_).argmin())
        out[y, left - 5:left] = 150
        text.append((6, y - 6, f'{hz_ // 1000}k' if hz_ >= 1000 else str(hz_), (170, 170, 170)))
    base = 28 + tall + 8
    window = 3.0 if n > 8 * sr else 0.1
    curve = loudness_curve(np.pad(x, ((0, 0), (int(window * sr / 2),) * 2), mode='wrap' if n > 8 * sr else 'constant'), sr, window, max(n / sr / plot, 0.005))
    if len(curve):
        y = np.interp(np.linspace(0, len(curve) - 1, plot), np.arange(len(curve)), curve)
        ref = max(y.max(), -40)
        for k, v in enumerate(y):
            h = int(np.clip((v - ref + 24) / 26, 0, 1) * low)
            out[base + low - h:base + low, left + k] = (74, 148, 150)
        text.append((left + 4, base + 2, f'loudness (top {ref:.0f} LUFS, floor {ref - 24:.0f})', (190, 220, 220)))
    if m.get('loop') and m['loop'][0]:
        out[28:base + low, left + int(m['loop'][0] / n * plot)] = (120, 255, 160)
    seconds = n / sr
    step = next((s for s in (0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60) if seconds / s <= 12), 120)
    for k in range(int(seconds / step) + 1):
        c = left + min(plot - 1, int(k * step / seconds * plot))
        out[base + low:base + low + 5, c] = 150
        text.append((c + 2, base + low + 6, f'{k * step:g}s', (170, 170, 170)))
    p = PROFILES.get(m.get('role') or '')
    ox = left + plot + 14
    for k, (name, have) in enumerate(zip(BAND_NAMES, m['bands'])):
        y = 40 + k * 32
        text.append((ox, y - 11, f'{name} {have:.0f} dB', (200, 200, 200)))
        out[y + 3:y + 13, ox:ox + int(np.clip((have + 42) / 42, 0, 1) * 180)] = (214, 128, 72)
        if p:
            t = ox + int(np.clip((p.bands[k] + 42) / 42, 0, 1) * 180)
            out[y:y + 16, t:t + 2] = (245, 245, 245)
    if p:
        text.append((ox, 40 + 9 * 32 - 8, f'white marks: typical {m["role"]}', (170, 170, 170)))
    return out, text


def picture(path, *tracks) -> Path:
    panels = [_panel(x, sr, m, title) for title, x, sr, m in tracks]
    img = np.concatenate([p for p, _ in panels])
    path = Path(path).with_suffix('.png')
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image, ImageDraw
        im = Image.fromarray(img)
        pen, y = ImageDraw.Draw(im), 0
        for p, words in panels:
            for a, b, s, colour in words:
                pen.text((a, y + b), s, fill=colour)
            y += p.shape[0]
        im.save(path)
    except ImportError:
        _write_png(path, img)
    return path


def compare(a, b, out, role: str | None = None, names=('A', 'B'), turn: float = 12.0) -> dict:
    from .mix import write_wav
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    clips, figures = [], []
    for path in (a, b):
        x, sr, loop = load(path)
        figures.append(measure(x, sr, loop, role))
        clips.append((x, sr))
    if clips[0][1] != clips[1][1]:
        raise ValueError('the two files have different sample rates')
    sr = clips[0][1]
    own = [m['lufs'] if 'lufs' in m else m['loudness'] for m in figures]
    target = min(min(o + (-1.5 - m['true_peak']) for o, m in zip(own, figures)), max(own))
    matched = [x * db(target - o) for (x, _), o in zip(clips, own)]
    for name, x in zip(names, matched):
        write_wav(out / f'{name}.wav', x, sr)
    n = min(x.shape[1] for x in matched)
    step, gap, fade = int(turn * sr), int(0.35 * sr), int(0.03 * sr)
    pieces = []
    for at in range(0, max(1, n - step // 2), step):
        for x in matched:
            cut = x[:, at:min(at + step, n)].copy()
            k = min(fade, cut.shape[1] // 2)
            cut[:, :k] *= np.linspace(0, 1, k)
            cut[:, -k:] *= np.linspace(1, 0, k)
            pieces += [cut, np.zeros((2, gap))]
        if len(pieces) >= 16:
            break
    write_wav(out / 'alternating.wav', np.concatenate(pieces, axis=1), sr)
    picture(out / 'comparison.png', *[(f'{name}: {Path(p).name}', x, sr, m) for name, p, x, m in zip(names, (a, b), matched, figures)])
    return dict(zip(names, figures))

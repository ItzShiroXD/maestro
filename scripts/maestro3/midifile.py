"""Score -> standard MIDI file, one track per part, supporting per-section tempo & meter changes."""
from __future__ import annotations

import struct
from pathlib import Path

PPQ = 480
PROGRAMS = {'strings': 48, 'strings_high': 48, 'tremolo': 44, 'spicc': 48, 'pizz': 45, 'violin': 40, 'viola': 41, 'cello': 42,
            'flute': 73, 'panflute': 75, 'ocarina': 79, 'whistle': 74, 'clarinet': 71, 'oboe': 68, 'bassoon': 70, 'horn': 60,
            'horns': 61, 'war_horns': 61, 'brass_stab': 62, 'trumpet': 56, 'trumpets': 61, 'low_brass': 57, 'choir': 52,
            'singer': 53, 'organ': 19, 'piano': 0, 'harp': 46, 'guitar': 24, 'harpsichord': 6, 'koto': 107, 'bass_pluck': 32,
            'electric_bass': 34, 'celesta': 8, 'glockenspiel': 9, 'music_box': 10, 'kalimba': 108, 'marimba': 12,
            'vibraphone': 11, 'handpan': 114, 'chimes': 14, 'bell': 14, 'glass': 92, 'epiano': 4, 'pad': 89, 'glass_pad': 88,
            'pluck_synth': 81, 'synth_arp': 81, 'synth_bass': 38, 'sub': 39, 'lead': 81, 'lead_guitar': 29, 'power_guitar': 30,
            'chip': 80, 'chip_tri': 80}
DRUMS = {'kick': 36, 'snare': 38, 'brush': 40, 'clap': 39, 'snap': 39, 'rim': 37, 'hat': 42, 'ride': 51, 'cymbal': 49, 'shaker': 70,
         'tom': 47, 'drum': 41, 'taiko': 41, 'timpani': 41, 'frame_drum': 64, 'hand_drum': 63, 'tambourine': 54, 'sleigh_bells': 54,
         'triangle': 81, 'woodblock': 76, 'claves': 75, 'anvil': 56, 'gong': 52}


def _var(n: int) -> bytes:
    out = [n & 0x7F]
    while n > 0x7F:
        n >>= 7
        out.append((n & 0x7F) | 0x80)
    return bytes(reversed(out))


def _track(events) -> bytes:
    body, now = b'', 0
    for tick, _, data in sorted(events, key=lambda e: (e[0], e[1])):
        body += _var(tick - now) + data
        now = tick
    body += b'\x00\xff\x2f\x00'
    return b'MTrk' + struct.pack('>I', len(body)) + body


def _text(kind: int, text: str) -> bytes:
    raw = text.encode('utf-8')
    return bytes([0xFF, kind]) + _var(len(raw)) + raw


def save(score, path) -> Path:
    from .score import Timeline
    tl = Timeline(score)
    lead = [(0, 0, _text(3, score.title))]
    for o in tl.occs:
        lead.append((int(o.start * PPQ), 1, _text(6, f'{o.label} ({o.key.name})')))
        steps = max(1, int(o.beats))
        for i in range(steps):
            a = o.start + i * o.beats / steps
            bpm = 60 * (o.beats / steps) / (tl.time(a + o.beats / steps) - tl.time(a))
            if not (lead and lead[-1][2][:2] == b'\xff\x51' and abs(lead[-1][2][-1] - (int(6e7 / bpm) & 255)) < 1):
                lead.append((int(a * PPQ), 0, b'\xff\x51\x03' + int(6e7 / bpm).to_bytes(3, 'big')))
    tracks, channel = [_track(lead)], 0
    all_ev = score.events(tl)
    for p in score.parts:
        events, drums = [(0, 0, _text(3, p.name))], p.voice is None or getattr(p.voice, 'kind', '') in ('drum', 'fx')
        ch = 9 if drums else channel % 16
        if not drums:
            events.append((0, 0, bytes([0xC0 | ch, PROGRAMS.get(getattr(p.voice, '__name__', ''), 0)])))
            channel += 2 if channel % 16 == 8 else 1
        for e in all_ev[p.name]:
            on, off = max(0, int(e.beat * PPQ)), max(1, int((e.beat + max(e.dur, 0.1)) * PPQ) - 4)
            name = getattr(e.voice or p.voice, '__name__', '')
            for n in e.notes if not drums else (DRUMS.get(name, 49),):
                v = max(1, min(127, int(e.vel * 100)))
                events += [(on, 2, bytes([0x90 | ch, int(n), v])), (max(off, on + 1), 1, bytes([0x80 | ch, int(n), 0]))]
        tracks.append(_track(events))
    path = Path(path).with_suffix('.mid')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'MThd' + struct.pack('>IHHH', 6, 1, len(tracks), PPQ) + b''.join(tracks))
    return path

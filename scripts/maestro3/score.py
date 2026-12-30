"""Maestro 3.0 composer's desk: form, per-section key modulations & meter changes, ensemble legato phrasing,
hi-hat choke groups, continuous section automation, multi-room routing, band-limited sidechain, bus compression
and fast draft mode.
"""
from __future__ import annotations

import inspect
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from itertools import islice
from typing import NamedTuple

import numpy as np

from . import drums as _drums
from .core import VOICES, rng_for, set_draft, trim
from .dsp import SR, db, midi, midi_hz, note_name
from .mix import Mix
from .theory import Chord, Key, chord, in_range, parse_tune, voicing

ROLES = {'line': (0.0, 0.34, 'melody', 0.008), 'pad': (-8.0, 0.45, 'harmony', 0.012), 'comp': (-7.0, 0.30, 'harmony', 0.006),
         'arp': (-8.0, 0.40, 'motion', 0.005), 'bass': (-1.0, 0.07, 'bass', 0.004), 'beat': (-1.5, 0.13, 'drums', 0.003),
         'hit': (-5.0, 0.35, 'fx', 0.0)}


def _parse_meter(meter) -> float:
    if isinstance(meter, str):
        top, _, bottom = meter.partition('/')
        return float(top) * 4 / float(bottom or 4)
    return float(meter)


class Occ(NamedTuple):
    """One appearance of a section in the piece."""
    name: str
    nth: int
    index: int
    start: float       # beats
    beats: float
    bar_beats: float   # beats per bar inside this section
    key: Key           # active Key inside this section

    @property
    def label(self):
        return self.name if self.nth == 1 else f'{self.name}.{self.nth}'

    @property
    def bars(self) -> int:
        return int(round(self.beats / self.bar_beats))


class Event(NamedTuple):
    beat: float
    dur: float
    notes: tuple
    vel: float
    occ: int
    marks: str = ''
    voice: object = None
    kw: dict = {}
    level: float = 0.0
    pan: float = 0.0
    choke: str = ''


@dataclass
class Part:
    name: str
    role: str
    where: str
    voice: object
    make: object
    kw: dict = field(default_factory=dict)
    level: float = 0.0
    pan: float = 0.0
    send: float | None = None
    bus: str | None = None
    echo: float = 0.0
    human: float = 1.0
    spread: float = 0.5
    ring: float | None = None
    strum: float = 0.0

    @property
    def track(self):
        return self.bus or ROLES[self.role][2]


class Timeline:
    """The form laid out in beats, seconds, per-section meters and per-section keys."""

    def __init__(self, score: 'Score', only: str | None = None):
        self.score, self.occs = score, []
        beat, seen = 0.0, {}
        for i, (name, bars) in enumerate(score._form):
            seen[name] = seen.get(name, 0) + 1
            # Resolve per-section meter and key using a provisional Occ.
            probe = Occ(name, seen[name], i, beat, bars * score.beats, score.beats, score.key)
            bar_b = score.beats
            for where, mval in score._meters:
                if match(where, probe):
                    bar_b = mval
            sec_key = score.key
            for where, kval in score._keys:
                if match(where, probe):
                    sec_key = kval
            occ = Occ(name, seen[name], i, beat, bars * bar_b, bar_b, sec_key)
            if only and not match(only, occ):
                continue
            self.occs.append(occ)
            beat += occ.beats
        self.beats = beat
        grid, secs = [0.0], [0.0]
        for o in self.occs:
            a, b = score.bpm, score.bpm
            for where, lo, hi in score._tempo:
                if match(where, o):
                    a, b = lo, hi
            steps = max(1, int(np.ceil(o.beats * 8)))
            u = (np.arange(steps) + 0.5) / steps
            grid += (o.start + (np.arange(steps) + 1) / steps * o.beats).tolist()
            secs += (secs[-1] + np.cumsum(60.0 / (a + (b - a) * u) * o.beats / steps)).tolist()
        self._grid, self._secs = np.array(grid), np.array(secs)
        self.seconds = float(secs[-1])
        self.harmony = self._harmony()

    def time(self, beat: float) -> float:
        if beat < 0:
            return beat * (self._secs[1] / self._grid[1])
        if beat > self.beats:
            return self.seconds + (beat - self.beats) * (self._secs[-1] - self._secs[-2]) / (self._grid[-1] - self._grid[-2])
        return float(np.interp(beat, self._grid, self._secs))

    def occ_at(self, beat: float) -> Occ:
        for o in self.occs:
            if o.start - 1e-6 <= beat < o.start + o.beats - 1e-6:
                return o
        return self.occs[-1] if beat >= self.beats else self.occs[0]

    def key_at(self, beat: float) -> Key:
        return self.occ_at(beat).key

    def pick(self, where: str) -> list[Occ]:
        found = [o for o in self.occs if match(where, o)]
        if not found and not any(match(where, o) for o in self.score.sections()):
            raise ValueError(f"no section matches {where!r}; the form is {self.score}")
        return found

    def _harmony(self) -> list[tuple[float, float, Chord | None, int]]:
        out = []
        for o in self.occs:
            bars = None
            for where, text_bars in self.score._chords:
                if match(where, o):
                    bars = text_bars
            if bars is None:
                continue
            count = o.bars
            for b in range(count):
                at = o.start + b * o.bar_beats
                for symbol, dur in bars[b % len(bars)]:
                    out.append((at, dur, chord(symbol) if symbol else None, o.index))
                    at += dur
        return out

    def chord_at(self, beat: float) -> tuple[Chord | None, float]:
        for at, dur, c, _ in self.harmony:
            if at - 1e-6 <= beat < at + dur - 1e-6:
                return c, at + dur
        return None, beat + 1e9


def match(where: str, occ: Occ) -> bool:
    hit = False
    for tok in where.split():
        no, tok = tok.startswith('-'), tok.lstrip('-')
        if tok in ('*', occ.name, f'{occ.name}.{occ.nth}'):
            hit = not no
    return hit


def _accepts(fn) -> set[str]:
    names: set[str] = set()
    for target in (fn, getattr(fn, 'phrase', None)):
        if target is None:
            continue
        try:
            p = inspect.signature(getattr(target, '__wrapped__', target)).parameters
        except (TypeError, ValueError):
            continue
        names |= set(p)
        if any(x.kind is x.VAR_KEYWORD for x in p.values()):
            names |= {'vel', 'variant', 'glide', 'vibrato', 'bright', 'attack', 'release', 'players', 'width'}
    return names


def _pattern(text, what) -> list[tuple[list[str], float | None]]:
    out = []
    for tok in str(text).replace('|', ' ').split():
        body, _, size = tok.partition(':')
        out.append((body.split('+'), float(size) if size else None))
    if not out:
        raise ValueError(f'{what}: empty pattern')
    return out


class Score:
    def __init__(self, title: str, bpm: float, meter=4, key: str = 'C major', seed: int = 1, swing: float = 0.0):
        self.title, self.bpm, self.beats, self.key, self.seed, self.swing = (
            title, bpm, _parse_meter(meter), Key.of(key), seed, swing)
        self._form: list[tuple[str, int]] = []
        self._chords, self._tempo, self._dynamics = [], [], []
        self._keys: list[tuple[str, Key]] = []
        self._meters: list[tuple[str, float]] = []
        self._autos: list[tuple[str, str, dict]] = []
        self.parts: list[Part] = []
        self._desk: list[tuple[str, tuple, dict]] = []
        self._loop_from: str | None = None

    # ------------------------------------------------------------------------------- the plan of the piece

    def form(self, text: str) -> 'Score':
        """'Omen:12 Charge:16 Soar:16 Bridge:8@7/8 Finale:16' — optional `@meter` per section."""
        self._form = []
        for tok in text.split():
            head, _, m_inline = tok.partition('@')
            name, _, bars = head.partition(':')
            if not re.fullmatch(r"[A-Za-z][\w']*", name):
                raise ValueError(f'section name {name!r}: use letters, digits and _')
            self._form.append((name, int(bars or 8)))
            if m_inline:
                self._meters.append((name, _parse_meter(m_inline)))
        return self

    def sections(self) -> list[Occ]:
        seen, out, beat = {}, [], 0.0
        for i, (name, bars) in enumerate(self._form):
            seen[name] = seen.get(name, 0) + 1
            probe = Occ(name, seen[name], i, beat, bars * self.beats, self.beats, self.key)
            bar_b = self.beats
            for where, mval in self._meters:
                if match(where, probe):
                    bar_b = mval
            sec_key = self.key
            for where, kval in self._keys:
                if match(where, probe):
                    sec_key = kval
            occ = Occ(name, seen[name], i, beat, bars * bar_b, bar_b, sec_key)
            out.append(occ)
            beat += occ.beats
        return out

    def _check(self, where: str) -> list[Occ]:
        if not self._form:
            raise ValueError('call form() first')
        hit = [o for o in self.sections() if match(where, o)]
        if not hit:
            raise ValueError(f'no section matches {where!r}; sections are {[o.label for o in self.sections()]}')
        return hit

    def loop_from(self, section: str) -> 'Score':
        self._check(section)
        self._loop_from = section
        return self

    def tempo(self, where: str, bpm: float, to: float | None = None) -> 'Score':
        self._check(where)
        self._tempo.append((where, bpm, bpm if to is None else to))
        return self

    def key_change(self, where: str, key) -> 'Score':
        """Modulate these sections to a new key (updates harmony=(), trills, bass approach tones and critique)."""
        self._check(where)
        self._keys.append((where, Key.of(key)))
        return self

    def modulate(self, where: str, semitones: int) -> 'Score':
        """Shift these sections up or down by `semitones` keeping the piece's mode (e.g. `s.modulate('Finale', +2)`)."""
        return self.key_change(where, self.key.transpose(semitones))

    def meter(self, where: str, meter) -> 'Score':
        """Change time signature for specific sections (e.g. `s.meter('Bridge', '7/8')` or `3`)."""
        self._check(where)
        self._meters.append((where, _parse_meter(meter)))
        return self

    def dynamics(self, levels: dict | None = None, **named) -> 'Score':
        for where, v in {**(levels or {}), **named}.items():
            self._check(where)
            self._dynamics.append((where, *(v if isinstance(v, (tuple, list)) else (v, v))))
        return self

    def automate(self, where: str, bus: str, *, high_cut=None, low_cut=None, level=None, width=None) -> 'Score':
        """Smoothly automate a bus parameter across the matching sections (e.g. `high_cut=(600, 15000)`)."""
        self._check(where)
        kw = {k: v for k, v in (('high_cut', high_cut), ('low_cut', low_cut), ('level', level), ('width', width))
              if v is not None}
        if kw:
            self._autos.append((where, bus, kw))
        return self

    def chords(self, where: str, text: str) -> 'Score':
        occs = self._check(where)
        bar_beats = occs[0].bar_beats
        if any(abs(o.bar_beats - bar_beats) > 1e-6 for o in occs):
            raise ValueError(f'chords for {where!r}: sections have different meters; set chords separately')
        bars = []
        for number, bar in enumerate(text.strip().strip('|').split('|'), 1):
            toks = bar.split()
            if toks == ['%']:
                bars.append(bars[-1])
                continue
            if not toks:
                raise ValueError(f'chords, bar {number} is empty')
            sizes = [float(t.partition(':')[2]) if ':' in t else None for t in toks]
            free = bar_beats - sum(x for x in sizes if x)
            share = free / max(1, sizes.count(None))
            one = [(None if t.partition(':')[0] in ('N.C.', '-') else t.partition(':')[0], x or share) for t, x in zip(toks, sizes)]
            if abs(sum(x for _, x in one) - bar_beats) > 1e-6 or min(x for _, x in one) <= 0:
                raise ValueError(f'chords, bar {number}: does not add up to {bar_beats:g} beats: {bar.strip()}')
            for symbol, _ in one:
                if symbol:
                    chord(symbol)
            bars.append(one)
        for o in occs:
            if o.bars % len(bars):
                raise ValueError(f'chords for {o.label}: {len(bars)} bars do not fit into {o.bars:g}')
        self._chords.append((where, bars))
        return self

    # ------------------------------------------------------------------------------------------- the parts

    def _add(self, role, where, voice, make, name, opts) -> Part:
        self._check(where)
        known = {k: opts.pop(k) for k in ('level', 'pan', 'send', 'bus', 'echo', 'human', 'spread', 'ring', 'strum') if k in opts}
        if voice is not None:
            ok = _accepts(voice)
            odd = [k for k in opts if ok and k not in ok and not _takes_any(voice)]
            if odd:
                raise TypeError(f'{getattr(voice, "__name__", voice)} has no setting {odd[0]!r}')
        name = name or getattr(voice, '__name__', role)
        taken = {p.name for p in self.parts}
        base, k = name, 2
        while name in taken:
            name, k = f'{base}_{k}', k + 1
        part = Part(name, role, where, voice, make, opts, **known)
        self.parts.append(part)
        return part

    def line(self, where: str, voice, text: str, octave: int = 0, harmony=(), name: str | None = None, **opts) -> 'Score':
        """A melody with legato phrasing on both solo and ensemble voices. Follows section keys & meters."""
        occs = self._check(where)
        bar_beats = occs[0].bar_beats
        what = f'{name or getattr(voice, "__name__", "line")} in {where}'
        notes, total = parse_tune(text, bar_beats, what)
        for o in occs:
            if total > o.beats + 1e-6 or abs(o.beats / total - round(o.beats / total)) > 1e-6:
                raise ValueError(f'{what}: {total:g} beats of melody do not fit the {o.beats:g} beats of {o.label}')
        steps = (0,) + (tuple(harmony) if isinstance(harmony, (tuple, list)) else (harmony,))

        def make(tl):
            out = []
            for o in tl.pick(where):
                for r in range(int(round(o.beats / total))):
                    for n in notes:
                        at = o.start + r * total + n.beat
                        active_key = o.key
                        for k in steps:
                            pitches = tuple(p + 12 * octave for p in n.pitches)
                            if k:
                                c = tl.chord_at(at)[0] if n.dur >= 1 else None
                                pitches = tuple(_agree(active_key.step(p, k) + 12 * octave, q, c) for p, q in zip(n.pitches, pitches))
                            out.append(Event(at, n.dur, pitches, n.vel, o.index, n.marks + (f'h{k}' if k else ''),
                                             level=-5.0 if k else 0.0, pan=0.25 if k else 0.0))
            return out
        self._add('line', where, voice, make, name, opts)
        return self

    def pad(self, where: str, voice, voices: int = 4, register=('F3', 'F5'), name: str | None = None, **opts) -> 'Score':
        lo, hi = (midi(x) for x in register)

        def make(tl):
            spans = _merge(tl, where)
            before, laid = None, []
            for _ in range(2):
                laid = []
                for at, dur, c, occ in spans:
                    if c:
                        before = voicing(c, voices, lo, hi, before)
                        laid.append(Event(at, dur, before, 0.75, occ))
            return laid
        self._add('pad', where, voice, make, name, opts)
        return self

    def comp(self, where: str, voice, rhythm: str = 'x . . . ', step: float = 0.5, voices: int = 3, register=('A3', 'E5'),
             length: float | None = None, name: str | None = None, **opts) -> 'Score':
        lo, hi = (midi(x) for x in register)
        cells = _cells(rhythm)
        self._fits(cells, step, where, 'comp rhythm')

        def make(tl):
            out, before = [], None
            for _ in range(2):
                out = []
                for o in tl.pick(where):
                    for i in range(int(round(o.beats / step))):
                        sign, at = cells[i % len(cells)], o.start + i * step
                        c, _end = tl.chord_at(at)
                        if sign in 'Xxo' and c:
                            before = voicing(c, voices, lo, hi, before)
                            held = 1
                            while cells[(i + held) % len(cells)] == '-' and i + held < o.beats / step:
                                held += 1
                            out.append(Event(at, length or held * step, before, {'X': 0.98, 'x': 0.78, 'o': 0.5}[sign], o.index))
            return out
        self._add('comp', where, voice, make, name, opts)
        return self

    def arp(self, where: str, voice, pattern: str = '0 1 2 3 2 1', step: float = 0.5, register: str = 'A3',
            tones: int = 4, name: str | None = None, **opts) -> 'Score':
        toks = _pattern(pattern, 'arp')
        low = midi(register)

        def make(tl):
            out = []
            for o in tl.pick(where):
                i, at = 0, 0.0
                while at < o.beats - 1e-6:
                    body, size = toks[i % len(toks)]
                    size, i = size or step, i + 1
                    c, _ = tl.chord_at(o.start + at)
                    if body == ['_'] and out:
                        out[-1] = out[-1]._replace(dur=out[-1].dur + size)
                    elif body != ['.'] and c:
                        ladder = in_range(_core(c, tones), low, low + 60)
                        idx = [int(b.rstrip("!'")) for b in body if b != '.']
                        loud = any('!' in b for b in body)
                        beat_one = abs(at / o.bar_beats - round(at / o.bar_beats)) < 1e-6
                        vel = 0.95 if loud else 0.80 if beat_one else 0.70
                        notes = tuple(ladder[k] if k >= 0 else ladder[0] - 12 for k in idx)
                        out.append(Event(o.start + at, size, notes, vel, o.index, "'" if any("'" in b for b in body) else ''))
                    at += size
            return out
        self._add('arp', where, voice, make, name, opts)
        return self

    def bass(self, where: str, voice, pattern: str = 'R:4', register=('E1', 'E3'), name: str | None = None, **opts) -> 'Score':
        lo, hi = (midi(x) for x in register)
        toks = _pattern(pattern, 'bass')
        top = min(hi + 5, midi(getattr(voice, 'high', None) or 'C8'))

        def make(tl):
            out, near = [], lo + 7
            for o in tl.pick(where):
                i, at = 0, o.start
                end = o.start + o.beats
                while at < end - 1e-6:
                    body, size = toks[i % len(toks)]
                    size, i = min(size or 1.0, end - at), i + 1
                    stop = at + size
                    mark = ''.join(x for x in body[0] if x in "!'")
                    tok = body[0].rstrip("!'")
                    while at < stop - 1e-6:
                        c, until = tl.chord_at(at)
                        dur = min(stop, until) - at
                        if tok != '.' and c:
                            root = _nearest(c.bass, near, lo, hi)
                            if tok == 'a':
                                c2, _ = tl.chord_at(until if until < tl.beats - 1e-6 else tl.occs[0].start)
                                goal = _nearest((c2 or c).bass, root, lo, hi)
                                k_now = tl.key_at(at)
                                note = k_now.step(goal, -1) if goal >= root else k_now.step(goal, 1)
                            else:
                                pc = {'R': c.bass, '8': c.bass, '3': c.root + c.third, '5': c.root + c.fifth,
                                      '7': c.root + (c.seventh or 12)}.get(tok)
                                if pc is None:
                                    raise ValueError(f'bass: unknown token {tok!r}')
                                note = root + 12 if tok == '8' else root if tok == 'R' else root + (pc - root) % 12
                                if note > top:
                                    note -= 12
                                if tok == 'R':
                                    near = 0.6 * root + 0.4 * (lo + hi) / 2
                            strong = abs((at - o.start) / o.bar_beats - round((at - o.start) / o.bar_beats)) < 1e-6
                            out.append(Event(at, dur, (int(note),), 0.98 if '!' in mark else 0.84 if strong else 0.76, o.index,
                                             "'" if "'" in mark else ''))
                        at += dur
            return out
        self._add('bass', where, voice, make, name, opts)
        return self

    def beat(self, where: str, patterns: dict, step: float = 0.25, fill: dict | None = None, fill_bars: int = 1,
             levels: dict | None = None, name: str | None = None, **opts) -> 'Score':
        def read_map(source):
            out = {}
            for key, value in source.items():
                text, extra = value if isinstance(value, tuple) else (value, {})
                if key in _drums.KIT:
                    fn, kw, lv, pan = _drums.KIT[key]
                elif key in VOICES:
                    fn, kw, lv, pan = VOICES[key], {}, -4, 0
                else:
                    raise ValueError(f'no drum called {key!r}; choose from {", ".join(_drums.KIT)}')
                cells = _cells(text)
                self._fits(cells, step, where, f'{key} pattern')
                extra = dict(extra)
                pan = extra.pop('pan', pan)
                lv += extra.pop('level', 0) + (levels or {}).get(key, 0)
                choke = _drums.CHOKE_GROUPS.get(key, '')
                out[key] = (cells, fn, {**kw, **extra}, lv, pan, choke)
            return out
        main, last = read_map(patterns), read_map(fill) if fill else None

        def make(tl):
            out = []
            for o in tl.pick(where):
                turn = o.beats - fill_bars * o.bar_beats if last else o.beats
                for source, a, b in ((main, 0.0, turn), (last or {}, turn, o.beats)):
                    for key, (cells, fn, kw, lv, pan, choke) in source.items():
                        for i in range(int(round((b - a) / step))):
                            sign = cells[i % len(cells)]
                            if sign in '.-_':
                                continue
                            vel = {'X': 1.0, 'x': 0.8, 'o': 0.45, 'r': 0.7, 'f': 0.9}[sign]
                            at = o.start + a + i * step
                            hit = Event(at, step, (), vel, o.index, '', fn, kw, lv, pan, choke)
                            out.append(hit)
                            if sign == 'r':
                                out.append(hit._replace(beat=at + step / 2, vel=0.6))
                            elif sign == 'f':
                                out.append(hit._replace(beat=at - 0.06, vel=0.45))
            return out
        self._add('beat', where, None, make, name or 'drums', opts)
        return self

    def hit(self, where: str, voice, at=1, note=None, beats: float | None = None, vel: float = 0.85, name: str | None = None,
            **opts) -> 'Score':
        raw_spots = []
        for x in (at if isinstance(at, (list, tuple)) else [at]):
            bar, _, beat = str(x).partition(':')
            raw_spots.append((int(bar) - 1, float(beat) - 1 if beat else 0.0))
        notes = tuple(int(midi(n)) for n in ([note] if isinstance(note, (str, int, float)) else note or ()))

        def make(tl):
            out = []
            for o in tl.pick(where):
                for b_idx, bt in raw_spots:
                    s = b_idx * o.bar_beats + bt
                    if s < o.beats:
                        out.append(Event(o.start + s, beats or 0.0, notes, vel, o.index))
            return out
        self._add('hit', where, voice, make, name, opts)
        return self

    def lead_in(self, where: str, voice, beats: float = 4, vel: float = 0.8, name: str | None = None, **opts) -> 'Score':
        def make(tl):
            return [Event(o.start - beats, beats, (), vel, o.index, 'into') for o in tl.pick(where)]
        self._add('hit', where, voice, make, name, opts)
        return self

    def _fits(self, cells, step, where, what):
        size = len(cells) * step
        for o in self._check(where):
            if abs(o.beats / size - round(o.beats / size)) > 1e-6:
                raise ValueError(f'{what}: {len(cells)} steps of {step:g} are {size:g} beats, which does not fit the '
                                 f'{o.beats:g} beats of {o.label} evenly')

    # ------------------------------------------------------------------------------------------ the desk

    def _set(self, how, *args, **kw):
        self._desk.append((how, args, kw))
        return self

    def tone(self, bus, **kw): return self._set('tone', bus, **kw)
    def drive(self, bus, amount): return self._set('drive', bus, amount)
    def width(self, bus, amount): return self._set('width', bus, amount)
    def space(self, bus, space, size=1.0, bright=1.0): return self._set('bus_space', bus, space, size=size, bright=bright)
    def compress(self, bus, amount=1.0, punch=0.0): return self._set('compress', bus, amount=amount, punch=punch)
    def duck(self, bus, by='drums', depth=3.0, release=0.18, band=None):
        return self._set('duck', bus, by=by, depth=depth, release=release, band=band)
    def level(self, bus, change_db): return self._set('level', bus, change_db)

    def echo(self, beats: float, feedback: float = 0.42, tone: float = 3200.0):
        return self._set('echo', beats * 60 / self.bpm, feedback, tone)

    # --------------------------------------------------------------------------------------- performance

    def events(self, timeline: Timeline | None = None) -> dict[str, list[Event]]:
        tl = timeline or Timeline(self)
        by_index = {o.index: o for o in tl.occs}
        out = {}
        for p in self.parts:
            made = []
            for e in p.make(tl) if tl.pick(p.where) else []:
                o = by_index[e.occ]
                lift = 0.0
                for where, a, b in self._dynamics:
                    if match(where, o):
                        lift = a + (b - a) * min(1.0, max(0.0, (e.beat - o.start) / o.beats))
                beat = e.beat
                if self.swing and abs((beat * 2) % 2 - 1) < 1e-6:
                    beat += self.swing / 6
                made.append(e._replace(beat=beat, vel=e.vel * 10 ** (lift / 30)))
            out[p.name] = sorted(made, key=lambda e: e.beat)
        return out

    def perform(self, space='hall', size: float = 1.0, loop: bool = True, only: str | None = None, tail: float = 5.0,
                solo=None, draft: bool = False):
        set_draft(draft)
        try:
            tl = Timeline(self, only)
            if not tl.occs:
                raise ValueError('nothing to play')
            events = self.events(tl)
            start = 0.0
            if self._loop_from and loop and not only:
                start = next(o.start for o in tl.occs if match(self._loop_from, o))
            t0, total = tl.time(start), tl.seconds
            extra = 0.0
            if start:
                extra = min(4.0, (total - t0) / 2)
            mix = Mix(total + extra, space=space, size=size, loop=loop and not start, seed=self.seed,
                      tail=0.0 if loop else tail)
            lowest: dict[str, float] = {}
            for p in self.parts:
                if solo and p.name not in solo and p.track not in solo:
                    continue
                level, send, bus, scatter = ROLES[p.role]
                send = send if p.send is None else p.send
                rng = rng_for(self.seed, self.title, p.name)
                for sound, at, gain, pan, note, cut_at in _render(self._sounds(p, events[p.name], tl, rng, level, scatter * p.human)):
                    if cut_at is not None:
                        max_s = max(64, int((cut_at - at) * SR))
                        if sound.shape[-1] > max_s:
                            sound = np.array(sound[..., :max_s], copy=True)
                            fk = min(int(0.015 * SR), max_s // 2)
                            sound[..., -fk:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, fk + 1) / fk)
                    if note:
                        lowest[p.track] = min(lowest.get(p.track, 200), note)
                    mix.add(sound, at, gain, pan, send, p.track, p.echo)
                    if start and t0 - 1e-6 <= at < t0 + extra:
                        mix.add(sound, at + total - t0, gain, pan, send, p.track, p.echo)
            set_by_hand = {args[0] for how, args, _ in self._desk if how == 'tone'}
            for bus, note in lowest.items():
                if bus not in set_by_hand and bus not in ('bass', 'drums', 'fx'):
                    mix.tone(bus, low_cut=min(140.0, midi_hz(note) * 0.7))
            for how, args, kw in self._desk:
                getattr(mix, how)(*args, **kw)
            for where, bus, kw in self._autos:
                for o in tl.pick(where):
                    a_s, b_s = tl.time(o.start), tl.time(o.start + o.beats)
                    mix.automate(bus, a_s, b_s, **kw)
                    if start and o.start >= start - 1e-6 and a_s < t0 + extra:
                        mix.automate(bus, a_s + total - t0, min(b_s + total - t0, total + extra), **kw)
            return mix, tl, (t0, total, extra) if start else None
        finally:
            set_draft(False)

    def _sounds(self, p: Part, events, tl: Timeline, rng, role_level, scatter):
        takes: dict = {}
        ordinary = []
        phrasing = p.role == 'line' and getattr(p.voice, 'phrase', None) and not p.ring
        if phrasing:
            by_line: dict[str, list[Event]] = {}
            for e in events:
                if len(e.notes) > 1:
                    ordinary.append(e)
                else:
                    by_line.setdefault((re.findall(r'h-?\d+', e.marks) or [''])[0], []).append(e)
            for k, line in by_line.items():
                yield from self._phrases(p, line, tl, rng_for(self.seed, p.name, k), role_level, scatter)
        else:
            ordinary = events
        # Precompute choke cut times for drum groups (e.g. closed hat cuts ringing open hat).
        next_choke: dict[int, float | None] = {}
        if any(e.choke for e in ordinary):
            by_grp: dict[str, list[int]] = {}
            for idx, e in enumerate(ordinary):
                if e.choke:
                    by_grp.setdefault(e.choke, []).append(idx)
            for indices in by_grp.values():
                for pos_i, idx in enumerate(indices):
                    if pos_i + 1 < len(indices):
                        nxt_beat = ordinary[indices[pos_i + 1]].beat
                        if nxt_beat > ordinary[idx].beat + 1e-5:
                            next_choke[idx] = tl.time(nxt_beat)
        shape = _contour(ordinary) if p.role == 'line' else {}
        for i, e in enumerate(ordinary):
            fn = e.voice or p.voice
            ok, kw = _accepts(fn), {**p.kw, **e.kw}
            wobble = float(rng.normal(0, 1)) * scatter
            at = tl.time(e.beat) + np.clip(wobble, -2.5 * scatter, 2.5 * scatter)
            secs = max(0.03, tl.time(e.beat + e.dur) - tl.time(e.beat))
            vel = e.vel * (1 + 0.045 * float(rng.normal(0, 1)) * min(1.5, p.human)) + shape.get(i, 0.0)
            if '^' in e.marks:
                vel *= 1.15
            gain = trim(fn) * db(role_level + p.level + e.level)
            notes = e.notes or (None,)
            gain /= len(notes) ** 0.5
            cut_at = next_choke.get(i)
            for j, note in enumerate(notes):
                q = float(np.clip(round(vel * 10) / 10, 0.3, 1.1))
                extra = dict(kw)
                if 'vel' in ok:
                    extra['vel'] = q
                key = (id(fn), note)
                takes[key] = takes.get(key, -1) + 1
                if 'variant' in ok:
                    extra['variant'] = takes[key] % (2 if getattr(fn, 'kind', '') == 'sustain' else 4)
                g = gain * (max(vel, 0.05) / (q if 'vel' in ok else 0.8)) ** 1.5
                pan = p.pan + e.pan
                if note is None:
                    if e.dur and 'dur' in ok and 'dur' not in extra and (e.marks == 'into' or p.role == 'hit'):
                        extra['dur'] = round(secs, 3)
                    sound = partial(fn, **extra)
                else:
                    if len(notes) > 1:
                        pan += p.spread * (j / (len(notes) - 1) * 2 - 1) * (0.5 + 0.5 * j / (len(notes) - 1))
                    elif p.role == 'arp':
                        pan += p.spread * float(np.clip((note - 69) / 24, -1, 1))
                    sound = partial(fn, midi_hz(note), self._length(fn, p, secs, "'" in e.marks), **extra)
                yield sound, max(at + j * p.strum, 0 if at > -1e-3 and e.beat >= 0 else at), g, float(np.clip(pan, -1, 1)), note, cut_at
                if 't' in e.marks and note is not None:
                    yield from self._trill(fn, note, at, secs, extra, g, pan, tl.key_at(e.beat))

    def _trill(self, fn, note, at, secs, extra, g, pan, active_key):
        above, n = active_key.step(note, 1), int(secs / 0.09)
        for k in range(1, n):
            yield partial(fn, midi_hz(above if k % 2 else note), 0.3, **extra), at + k * 0.09, g * 0.6, pan, note, None

    @staticmethod
    def _length(fn, p, secs, short):
        kind = getattr(fn, 'kind', 'sustain')
        if short:
            secs *= 0.45
        if kind == 'pluck':
            ring = p.ring if p.ring is not None else {'bass': 0.15, 'comp': 0.35}.get(p.role, 0.9)
            return round((min(secs, 6.0) + (0.12 if short else ring)) * 20) / 20
        return round(secs, 3)

    def _phrases(self, p: Part, events, tl, rng, role_level, scatter):
        """Join touching notes into breaths and let the solo or ensemble voice perform each phrase."""
        gain = trim(p.voice) * db(role_level + p.level)
        pans = p.pan + (events[0].pan if events else 0)
        shape = _contour(events)
        run, takes = [], 0
        for i, e in enumerate(events):
            a, b = tl.time(e.beat), tl.time(e.beat + e.dur)
            nudge = float(np.clip(rng.normal(0, 1), -2, 2)) * scatter
            short = "'" in e.marks
            end = a + (b - a) * 0.45 if short else b - min(0.22, 0.3 * (b - a)) if ',' in e.marks else b
            vel = max(0.25, (e.vel + shape.get(i, 0.0)) * (1.14 if ('!' in e.marks or '^' in e.marks) else 1.0)
                      * (1 + 0.03 * float(rng.normal(0, 1))))
            expr = ''.join(ch for ch in e.marks if ch in '^/\\v')
            hop = [(a, end, e.notes[0], vel, expr)]
            if 't' in e.marks:
                above = tl.key_at(e.beat).step(e.notes[0], 1)
                n = max(2, int((end - a) / 0.085))
                w = (end - a) / n
                hop = [(a + k * w, a + (k + 1) * w, above if k % 2 else e.notes[0], vel * (1 if k == 0 else .9),
                        expr if k == 0 else '') for k in range(n)]
            hop[0] = (max(0.0, a + nudge),) + hop[0][1:]
            run += hop
            nxt = events[i + 1] if i + 1 < len(events) else None
            joined = nxt and abs(nxt.beat - e.beat - e.dur) < 0.02 and not short and ',' not in e.marks
            if joined and run[-1][1] - run[0][0] < 18.0:
                continue
            t0 = run[0][0]
            notes = []
            for k, (s, f, m, v, mk) in enumerate(run):
                follow = run[k + 1][0] if k + 1 < len(run) else f
                notes.append((s - t0, max(0.04, follow - s), midi_hz(m), min(v, 1.15), mk))
            yield (partial(p.voice.phrase, notes, variant=takes, **p.kw), t0, gain * db(e.level),
                   float(np.clip(pans, -1, 1)), min(m for _, _, m, _, _ in run), None)
            run, takes = [], takes + 1

    # --------------------------------------------------------------------------------------- the results

    def master(self, profile: str = 'explore', space='hall', size: float = 1.0, loop: bool = True, only: str | None = None,
               solo=None, tail: float = 5.0, draft: bool = False, **kw):
        """Perform, mix and master. Set `draft=True` for rapid ~3x faster preview renders while composing."""
        mix, tl, intro = self.perform(space, size, loop, only, tail, solo, draft=draft)
        if not loop:
            kw.setdefault('fade', min(1.0, tail / 3))
        set_draft(draft)
        try:
            out = mix.master(profile=profile, **kw)
        finally:
            set_draft(False)
        if intro:
            _close_loop(out, *intro)
        out.tags = {'title': self.title, 'comment': 'Made with Maestro 3.0', 'encoder_tool': 'Maestro 3.0'}
        out.sections = [{'name': o.label, 'start_seconds': round(tl.time(o.start), 4), 'bars': o.bars,
                         'key': o.key.name, 'beats_per_bar': o.bar_beats}
                        for o in tl.occs]
        out.report.update(bpm=self.bpm, beats_per_bar=self.beats, key=self.key.name, engine='Maestro 3.0',
                          draft=bool(draft))
        return out

    def critique(self) -> list[str]:
        from .critique import critique
        return critique(self)

    def to_midi(self, path):
        from .midifile import save
        return save(self, path)

    def __str__(self):
        occs = self.sections()
        tl = Timeline(self)
        wide = max([len(p.name) for p in self.parts] + [8])
        head = f'{self.title} | {self.key.name} | {self.bpm:g} bpm | {self.beats:g} beats a bar | ' \
               f'{sum(b for _, b in self._form)} bars | {tl.seconds:.1f} s'
        cells = [max(len(o.label), 3) for o in occs]
        rows = [' ' * wide + '  ' + ' '.join(o.label.ljust(c) for o, c in zip(occs, cells)),
                'seconds'.ljust(wide) + '  ' + ' '.join(f'{tl.time(o.start):.0f}'.ljust(c) for o, c in zip(occs, cells))]
        for p in self.parts:
            rows.append(p.name.ljust(wide) + '  ' + ' '.join(('#' * c if match(p.where, o) else '.' * c) for o, c in zip(occs, cells)))
        return '\n'.join([head] + rows)


# ------------------------------------------------------------------------------------------------ helpers

def _render(jobs, window: int = 64):
    jobs = iter(jobs)
    with ThreadPoolExecutor(min(8, os.cpu_count() or 2)) as pool:
        while batch := list(islice(jobs, window)):
            for (_, *rest), sound in zip(batch, pool.map(lambda j: j[0](), batch)):
                yield (sound, *rest)


def _takes_any(fn) -> bool:
    try:
        return any(x.kind is x.VAR_KEYWORD for x in inspect.signature(getattr(fn, '__wrapped__', fn)).parameters.values())
    except (TypeError, ValueError):
        return True


def _cells(text: str) -> str:
    cells = re.sub(r'[\s|]', '', text)
    odd = set(cells) - set('Xxorf.-_')
    if odd or not cells:
        raise ValueError(f'pattern {text!r}: use X x o r f and . - (found {sorted(odd)})')
    return cells


def _merge(tl: Timeline, where: str):
    want = {o.index for o in tl.pick(where)}
    by_idx = {o.index: o for o in tl.occs}
    out = []
    for at, dur, c, occ in tl.harmony:
        if occ not in want:
            continue
        bar_b = by_idx[occ].bar_beats
        if out and out[-1][2] == c and abs(out[-1][0] + out[-1][1] - at) < 1e-6 and out[-1][3] == occ \
                and out[-1][1] + dur <= 2 * bar_b + 1e-6:
            out[-1] = (out[-1][0], out[-1][1] + dur, c, occ)
        else:
            out.append((at, dur, c, occ))
    return out


def _core(c: Chord, tones: int) -> set[int]:
    order = [0, c.third, c.fifth] + ([c.seventh] if c.seventh else []) + [t for t in c.tones]
    pcs = list(dict.fromkeys((c.root + t) % 12 for t in order if (t == 0 or t in c.tones)))
    return set(pcs[:max(2, tones)])


def _agree(note: int, melody: int, c: Chord | None) -> int:
    if not c or note % 12 in (core := {*_core(c, 4), c.bass}):
        return note
    for d in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
        if (note + d) % 12 in core and abs(note + d - melody) >= 3:
            return note + d
    return note


def _nearest(pc: int, near: float, lo: float, hi: float) -> int:
    options = in_range({pc % 12}, lo, hi) or in_range({pc % 12}, lo, lo + 11)
    return min(options, key=lambda n: (abs(n - near), n))


def _contour(events) -> dict[int, float]:
    if not events:
        return {}
    pitches = np.array([max(e.notes) if e.notes else 0 for e in events], dtype=float)
    lean = 0.010 * np.clip(pitches - pitches.mean(), -8, 8)
    for i, e in enumerate(events):
        if i + 1 == len(events) or events[i + 1].beat - (e.beat + e.dur) > 0.02 or ',' in e.marks:
            lean[i] -= 0.05
    return dict(enumerate(lean.tolist()))


def _close_loop(out, t0: float, total: float, extra: float) -> None:
    a, b = int(round((t0 + extra) * SR)), int(round((total + extra) * SR))
    k = int(0.08 * SR)
    fade = np.linspace(0, 1, k)

    def close(x):
        x = np.array(x[:, :b])
        x[:, b - k:b] = x[:, b - k:b] * (1 - fade) + x[:, a - k:a] * fade
        return x.astype(x.dtype)
    out.audio = close(out.audio)
    out.stems = {name: close(x) for name, x in out.stems.items()}
    out.loop, out.loop_start = True, a
    out.report.update(loop=True, seconds=b / SR, intro_seconds=round(t0, 4))


def describe(notes) -> str:
    return ' '.join(note_name(n) for n in notes)

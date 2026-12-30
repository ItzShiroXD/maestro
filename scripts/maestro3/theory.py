"""Notes on paper: chord symbols, keys, modulations, voice leading, melody language with expressive
articulations (`! ' , t ^ / \\ v`), and theme transformations (`vary`).

Melody language (used by `Score.line`), one token per note, bars split by `|`:

    D5:1.5  E5:.5   note : beats (the last length is remembered)      F5:1/3   fractions are fine
    r:1             rest                                              ~:2      hold the previous note on
    D4+F4+A4:2      several notes at once                             %        repeat the previous bar
    !  accent   '  short   ,  breath   t  trill
    ^  marcato/sfz   /  scoop/rip up   \\  fall off   v  vibrato bloom
    pp p mp mf f ff loudness from here on                             <  >     grow / fade to the next one
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

from .dsp import midi, note_name

PCS = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_TONIC_NAMES = ('C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B')


def pitch_class(name: str) -> int:
    return (PCS[name[0].upper()] + name.count('#') - name[1:].count('b')) % 12


# ----------------------------------------------------------------------------------------------- chords

@dataclass(frozen=True)
class Chord:
    name: str
    root: int
    bass: int
    tones: tuple[int, ...]
    third: int = 4
    fifth: int = 7
    seventh: int | None = None

    @property
    def pcs(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys((self.root + i) % 12 for i in self.tones))

    @property
    def scale_pcs(self) -> set[int]:
        return set(self.pcs) | {self.bass}


_TOKENS = re.compile(r'maj|min|dim|aug|sus2|sus4|sus|add[b#]?\d+|no\d|[b#]\d+|69|\d+|m|M|\+|-|°|o|ø')
_STEPS = {2: 14, 4: 17, 5: 7, 6: 9, 7: 10, 9: 14, 11: 17, 13: 21}


@lru_cache(maxsize=None)
def chord(symbol: str) -> Chord:
    """'Dm9', 'Bbmaj7#11', 'F/A', 'Gsus4', 'E5', 'C#dim7', 'A7b9', 'Fadd9', 'Bm7b5', 'C6/9'."""
    text = symbol.replace('6/9', '69').replace('Δ', 'maj7').replace('(', '').replace(')', '')
    m = re.fullmatch(r'([A-G][#b]?)([^/]*)(?:/([A-G][#b]?))?', text)
    if not m:
        raise ValueError(f'cannot read chord {symbol!r}')
    root, quality, bass = pitch_class(m[1]), m[2], pitch_class(m[3]) if m[3] else pitch_class(m[1])
    found = _TOKENS.findall(quality)
    if ''.join(found) != quality:
        raise ValueError(f'cannot read chord {symbol!r}: {quality!r}')
    third, fifth, seventh, major, colour, sus = 4, 7, None, False, [], False
    for i, tok in enumerate(found):
        if tok in ('m', 'min', '-'):
            third = 3
        elif tok in ('maj', 'M'):
            major = True
            if i + 1 == len(found) or not found[i + 1].isdigit():
                seventh = None
        elif tok in ('dim', '°', 'o'):
            third, fifth = 3, 6
        elif tok == 'ø':
            third, fifth, seventh = 3, 6, 10
        elif tok in ('aug', '+'):
            fifth = 8
        elif tok.startswith('sus'):
            third, sus = (2 if tok == 'sus2' else 5), True
        elif tok.startswith('add'):
            n = int(tok[3:].lstrip('b#'))
            colour.append(_STEPS[n] + ('#' in tok) - ('b' in tok))
        elif tok.startswith('no'):
            if tok == 'no3':
                third = None
            elif tok == 'no5':
                fifth = None
        elif tok[0] in 'b#':
            n, bend = int(tok[1:]), 1 if tok[0] == '#' else -1
            if n == 5:
                fifth = 7 + bend
            else:
                colour.append(_STEPS[n] + bend)
        elif tok == '69':
            colour += [9, 14]
        elif tok == '5':
            third = None
        elif tok == '6':
            colour.append(9)
        else:
            n = int(tok)
            seventh = 9 if (fifth == 6 and third == 3 and n == 7 and 'ø' not in quality) else (11 if major else 10)
            if n >= 9:
                colour.append(_STEPS[n])
            if n == 13:
                colour.append(14)
            if n == 11 and third == 4 and not sus:
                third = None
    tones = [t for t in (third, seventh) if t is not None] + colour + [0] + ([fifth] if fifth is not None else [])
    return Chord(symbol, root, bass, tuple(dict.fromkeys(tones)), third if third is not None else 7,
                 fifth if fifth is not None else 7, seventh)


def transpose_chords(text: str, semitones: int) -> str:
    """Transpose every chord symbol in a bar string by `semitones` (e.g. +2 for an iconic boss modulation)."""
    def shift_root(m):
        pc = (pitch_class(m.group(1)) + semitones) % 12
        return _TONIC_NAMES[pc]
    out_bars = []
    for bar in text.strip().strip('|').split('|'):
        toks = []
        for tok in bar.split():
            if tok in ('%', 'N.C.', '-'):
                toks.append(tok)
                continue
            sym, sep, dur = tok.partition(':')
            head, ssep, bass = sym.partition('/')
            m = re.match(r'^([A-G][#b]?)(.*)$', head)
            if m:
                head = _TONIC_NAMES[(pitch_class(m.group(1)) + semitones) % 12] + m.group(2)
            if bass:
                bass = _TONIC_NAMES[(pitch_class(bass) + semitones) % 12]
            toks.append(f'{head}{ssep}{bass}{sep}{dur}')
        out_bars.append(' '.join(toks))
    return ' | '.join(out_bars)


# ------------------------------------------------------------------------------------------------- keys

SCALES = {
    'major': (0, 2, 4, 5, 7, 9, 11), 'minor': (0, 2, 3, 5, 7, 8, 10), 'dorian': (0, 2, 3, 5, 7, 9, 10),
    'phrygian': (0, 1, 3, 5, 7, 8, 10), 'lydian': (0, 2, 4, 6, 7, 9, 11), 'mixolydian': (0, 2, 4, 5, 7, 9, 10),
    'locrian': (0, 1, 3, 5, 6, 8, 10), 'harmonic minor': (0, 2, 3, 5, 7, 8, 11),
    'melodic minor': (0, 2, 3, 5, 7, 9, 11), 'phrygian dominant': (0, 1, 4, 5, 7, 8, 10),
    'double harmonic': (0, 1, 4, 5, 7, 8, 11), 'pentatonic': (0, 2, 4, 7, 9), 'minor pentatonic': (0, 3, 5, 7, 10),
    'blues': (0, 3, 5, 6, 7, 10), 'hirajoshi': (0, 2, 3, 7, 8), 'insen': (0, 1, 5, 7, 10),
    'whole tone': (0, 2, 4, 6, 8, 10), 'octatonic': (0, 1, 3, 4, 6, 7, 9, 10),
}


@dataclass(frozen=True)
class Key:
    name: str
    tonic: int = 0
    steps: tuple[int, ...] = SCALES['major']

    @classmethod
    def of(cls, text) -> 'Key':
        if isinstance(text, Key):
            return text
        tonic, _, scale = text.strip().partition(' ')
        scale = scale.strip().lower() or 'major'
        if scale not in SCALES:
            raise ValueError(f"unknown scale {scale!r}; choose from {', '.join(SCALES)}")
        return cls(text, pitch_class(tonic), SCALES[scale])

    def transpose(self, semitones: int) -> 'Key':
        """Shift the tonic by `semitones` while preserving the scale mode."""
        new_tonic = (self.tonic + semitones) % 12
        _, _, scale = self.name.strip().partition(' ')
        scale = scale.strip() or 'major'
        return Key(f'{_TONIC_NAMES[new_tonic]} {scale}', new_tonic, self.steps)

    @property
    def pcs(self) -> set[int]:
        return {(self.tonic + s) % 12 for s in self.steps}

    def degree(self, note: float) -> tuple[int, int]:
        octave, rest = divmod(int(round(note)) - self.tonic, 12)
        i = max(k for k, s in enumerate(self.steps) if s <= rest)
        return octave * len(self.steps) + i, rest - self.steps[i]

    def pitch(self, degree: int, bend: int = 0) -> int:
        octave, i = divmod(degree, len(self.steps))
        return self.tonic + 12 * octave + self.steps[i] + bend

    def step(self, note: float, by: int) -> int:
        d, bend = self.degree(note)
        return self.pitch(d + by, bend if by % len(self.steps) == 0 else 0)


# ---------------------------------------------------------------------------------------- voice leading

def in_range(pcs, low: int, high: int) -> list[int]:
    return [n for n in range(int(low), int(high) + 1) if n % 12 in pcs]


def voicing(c: Chord, voices: int, low: int, high: int, before=None, open_low: bool = True) -> tuple[int, ...]:
    """The best way to lay out a chord between `low` and `high`: complete, open at the bottom, close to `before`."""
    pool = in_range(c.pcs, low, high)
    if len(pool) <= voices:
        return tuple(pool)
    if len(pool) > 18:
        centre = sum(before) / len(before) if before else (low + high) / 2
        pool = sorted(sorted(pool, key=lambda n: abs(n - centre))[:18])
    need = [(c.root + t) % 12 for t in c.tones if t not in (0, c.fifth)][:voices]
    best, best_cost = None, 1e9
    for notes in itertools.combinations(pool, voices):
        have = {n % 12 for n in notes}
        cost = 9.0 * sum(p not in have for p in need) + 2.5 * (voices - len(have))
        for a, b in zip(notes, notes[1:]):
            gap = b - a
            if gap <= 2:
                cost += 4.0 if gap == 1 else 1.2
            if open_low and a < 52 and gap < 7:
                cost += (52 - a) * 0.35 + 2.0
            if gap > 12:
                cost += (gap - 12) * 0.8
        if voices > 1 and notes[-1] - notes[-2] == 1:
            cost += 4.0
        if before:
            pairs = list(zip(before, notes)) if len(before) == len(notes) else []
            cost += sum(abs(a - b) for a, b in pairs) * 0.55 if pairs else abs(sum(before) / len(before) - sum(notes) / voices)
            cost += 0.35 * abs(before[-1] - notes[-1])
            for (a1, b1), (a2, b2) in itertools.combinations(pairs, 2):
                if a1 != b1 and (a2 - a1) % 12 == (b2 - b1) % 12 and (a2 - a1) % 12 in (0, 7):
                    cost += 1.0
        else:
            cost += abs(sum(notes) / voices - (low + high) / 2) * 0.25
        if cost < best_cost:
            best, best_cost = notes, cost
    return best


# --------------------------------------------------------------------------------------- melody language

DYNAMICS = {'pp': 0.42, 'p': 0.54, 'mp': 0.67, 'mf': 0.80, 'f': 0.92, 'ff': 1.05}
_NOTE = r'[A-G][#b]*-?\d'
_MARKS = r"[!',t^/\\v]*"
_TOKEN = re.compile(rf"(/?)(r|~|{_NOTE}(?:\+{_NOTE})*)(?::([\d./]+))?({_MARKS})")


@dataclass
class Note:
    beat: float
    dur: float
    pitches: list[int]
    vel: float = 0.8
    marks: str = ''
    bar: int = 0
    where: str = field(default='', repr=False)


def _length(text: str) -> Fraction:
    return Fraction(text if '/' in text else text.lstrip('.') and ('0' + text if text.startswith('.') else text))


def parse_tune(text: str, beats: float | None = None, what: str = 'line') -> tuple[list[Note], float]:
    """Read a melody. With `beats` per bar every bar is checked, and mistakes are named by bar number."""
    bars = [b.split() for b in text.strip().strip('|').split('|')]
    barred = len(bars) > 1
    notes: list[Note] = []
    anchors: list[list] = [[Fraction(0), 0.8, None]]
    now, length = Fraction(0), Fraction(1)
    before: list[str] = []
    for number, bar in enumerate(bars, 1):
        if bar == ['%']:
            bar = before
        before, start = bar, now
        for tok in bar:
            if tok in DYNAMICS:
                anchors.append([now, DYNAMICS[tok], None])
                continue
            if tok in ('<', '>'):
                anchors[-1][2] = now
                continue
            m = _TOKEN.fullmatch(tok)
            if not m:
                raise ValueError(f'{what}, bar {number}: cannot read {tok!r}')
            lead_mk, body_tok, dur_tok, trail_mk = m[1], m[2], m[3], m[4]
            marks_tok = lead_mk + trail_mk
            length = _length(dur_tok) if dur_tok else length
            if body_tok == '~':
                if not notes:
                    raise ValueError(f'{what}, bar {number}: nothing to hold on to')
                notes[-1].dur += float(length)
                notes[-1].marks += marks_tok
            elif body_tok != 'r':
                notes.append(Note(float(now), float(length), [int(midi(n)) for n in body_tok.split('+')],
                                  marks=marks_tok, bar=number))
            now += length
        if beats and barred and bar and abs(float(now - start) - beats) > 1e-6:
            raise ValueError(f'{what}, bar {number}: {float(now - start):g} beats, but a bar has {beats:g}: '
                             f"{' '.join(bar)}")
    for n in notes:
        i = max(k for k, a in enumerate(anchors) if a[0] <= n.beat + 1e-9)
        at, vel, ramp_s = anchors[i]
        if ramp_s is not None and i + 1 < len(anchors) and n.beat >= ramp_s:
            end, goal, _ = anchors[i + 1]
            vel += (goal - vel) * float((Fraction(n.beat).limit_denominator(960) - ramp_s) / max(end - ramp_s, Fraction(1, 960)))
        n.vel = vel
    return notes, float(now)


def vary(text: str, key='C major', steps: int = 0, octave: int = 0, flip: bool = False, reverse: bool = False,
         stretch: float = 1, to=None, semitones: int = 0) -> str:
    """Develop a theme instead of writing another one.

    `steps` moves along the scale, `semitones` transposes chromatically (exact key modulation!),
    `flip` inverts around its first note, `reverse` reverses, `stretch` scales rhythm, `to='D minor'` changes mode.
    """
    key, home = Key.of(key), Key.of(to) if to else None
    first = next((int(midi(m)) for m in re.findall(_NOTE, text)), 60)
    axis_step = key.degree(first)[0]

    def move(name: str) -> str:
        if semitones and not (steps or flip or home):
            return note_name(midi(name) + semitones + 12 * octave)
        d, bend = key.degree(midi(name))
        if flip:
            d, bend = 2 * axis_step - d, 0
        if steps % len(key.steps):
            bend = 0
        d += steps
        if home:
            if len(home.steps) != len(key.steps):
                raise ValueError('`to` needs a scale with as many notes as `key`')
            shift = (home.tonic - key.tonic + 6) % 12 - 6
            if bend > 0 and home.pitch(d, bend) >= home.pitch(d + 1):
                bend = 0
            n = home.pitch(d, bend)
            want = key.pitch(d, bend) + shift
            n += 12 * round((want - n) / 12)
        else:
            n = key.pitch(d, bend)
        return note_name(n + 12 * octave + semitones)

    def tok(t: str, last: list) -> str:
        m = _TOKEN.fullmatch(t)
        if not m or t in DYNAMICS:
            return t
        lead_mk, body_tok, dur_tok, trail_mk = m[1], m[2], m[3], m[4]
        last[0] = _length(dur_tok) if dur_tok else last[0]
        size = last[0] * Fraction(stretch).limit_denominator(64)
        body = body_tok if body_tok in 'r~' else '+'.join(move(n) for n in body_tok.split('+'))
        return f'{lead_mk}{body}:{size}{trail_mk}'

    last = [Fraction(1)]
    bars = [' '.join(tok(t, last) for t in bar.split()) for bar in text.strip().strip('|').split('|')]
    if reverse:
        words = [w for w in ' '.join(bars).split() if w not in DYNAMICS and w not in '<>']
        if '~' in ' '.join(words):
            raise ValueError('write held notes as one length before reversing')
        return ' '.join(reversed(words))
    return (' | ' if stretch == 1 else '  ').join(bars)

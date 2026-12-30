"""A second pair of eyes on the score, before any sound is made.

Everything here is a hint, not a law. Lines that start with '!' are almost always mistakes; the others are choices
worth making on purpose.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .dsp import midi, note_name


def critique(score) -> list[str]:
    from .score import Timeline
    tl = Timeline(score)
    played = score.events(tl)
    parts = {p.name: p for p in score.parts}
    out: list[str] = []
    bar = score.beats

    def place(e):
        o = next(o for o in tl.occs if o.index == e.occ)
        return f'{o.label} bar {int((e.beat - o.start) // bar) + 1}'

    # Notes an instrument does not have.
    for name, events in played.items():
        fn = parts[name].voice
        if not getattr(fn, 'pitched', False):
            continue
        lo, hi = midi(fn.low), midi(fn.high)
        off = [(e, n) for e in events for n in e.notes if not lo <= n <= hi]
        if off:
            e, n = off[0]
            out.append(f'! {name}: {len(off)} notes outside {fn.low}-{fn.high}, first {note_name(n)} in {place(e)}. Change octave or instrument.')

    # Held melody notes a semitone above or below a chord tone.
    for name, events in played.items():
        if parts[name].role != 'line':
            continue
        bad = []
        for e in events:
            c, _ = tl.chord_at(e.beat)
            if not c or e.dur < 1.0 or abs(e.beat - round(e.beat)) > 1e-6:
                continue
            for n in e.notes:
                pc = n % 12
                if pc not in c.scale_pcs and (pc - 1) % 12 in c.scale_pcs:
                    bad.append((e, n, c))
        if bad:
            e, n, c = bad[0]
            out.append(f'! {name}: {len(bad)} held notes clash with the chord, first {note_name(n)} over {c.name} in {place(e)}. '
                       'Shorten it, resolve it, or name it in the chord.')

    # Notes outside the key and the chord of the moment.
    scale, strange, total = score.key.pcs, Counter(), 0
    for name, events in played.items():
        for e in events:
            for n in e.notes:
                total += 1
                c, _ = tl.chord_at(e.beat)
                if n % 12 not in scale and not (c and n % 12 in c.scale_pcs):
                    strange[note_name(n)[:-1].rstrip('-')] += 1
    if strange and sum(strange.values()) > 0.02 * total:
        out.append(f'Outside {score.key.name} and the chords: ' + ', '.join(f'{k} x{v}' for k, v in strange.most_common(4)) + '. Intended?')

    # Mud: close intervals below about C3 between different notes at once.
    low = [(e.beat, e.beat + e.dur, n, name) for name, ev in played.items() for e in ev for n in e.notes
           if n < 50 and e.dur >= 0.5 and parts[name].voice is not None]
    muddy = {}
    for i, a in enumerate(sorted(low)):
        for b in sorted(low)[i + 1:i + 12]:
            if b[0] < a[1] - 0.25 and 0 < abs(a[2] - b[2]) < 5 and a[3] != b[3]:
                muddy.setdefault(tuple(sorted((a[3], b[3]))), []).append(a[0])
    for (x, y), at in muddy.items():
        if len(at) > 2:
            out.append(f'Mud: {x} and {y} play close intervals below D3 {len(at)} times. Leave the lowest octave to one of them.')

    # Melody habits.
    for name, events in played.items():
        if parts[name].role != 'line' or len(events) < 8:
            continue
        line = [max(e.notes) for e in events if e.notes]
        jumps = np.abs(np.diff(line))
        if np.mean(jumps > 7) > 0.3:
            out.append(f'{name}: {np.mean(jumps > 7):.0%} of its steps are larger than a fifth; it may not be singable.')
        filled = sum(e.dur for e in events)
        span = sum(o.beats for o in tl.pick(parts[name].where))
        if filled > 0.97 * span and span >= 8 * bar and not any(',' in e.marks for e in events):
            out.append(f'{name}: never breathes. Add rests or commas at phrase ends.')
        if max(line) - min(line) < 5:
            out.append(f'{name}: stays within {max(line) - min(line)} semitones; give it one high point.')
        by_occ = {}
        for e in events:
            by_occ.setdefault(e.occ, []).append((round(e.dur, 2), e.notes))
        rhythms = Counter(d for d, _ in sum(by_occ.values(), []))
        if len(rhythms) == 1:
            out.append(f'{name}: every note has the same length. A long note or a dotted one gives it a shape.')

    # Form: exact repeats, flat energy, weak return.
    prints, energy = {}, []
    for o in tl.occs:
        mine = tuple((name, tuple((round(e.beat - o.start, 3), e.notes, round(e.vel, 2)) for e in ev if e.occ == o.index))
                     for name, ev in played.items() if any(e.occ == o.index for e in ev))
        for other, stamp in prints.items():
            if stamp == mine:
                out.append(f'{o.label} is a copy of {other}. Add or drop a layer, change the octave, or vary the tune.')
                break
        prints[o.label] = mine
        notes = [(e.vel ** 3) * max(1, len(e.notes)) for _, ev in played.items() for e in ev if e.occ == o.index]
        energy.append(sum(notes) / o.beats)
    if len(energy) > 2 and max(energy) < 1.35 * max(min(energy), 1e-6):
        out.append('Every section is about equally busy. Let one drop back and one stand out, or the loop will feel flat.')
    if tl.harmony and len(tl.harmony) > 3:
        first, last = tl.harmony[0][2], tl.harmony[-1][2]
        if score._loop_from:
            start = next(o.start for o in tl.occs if o.name == score._loop_from.split('.')[0])
            first = tl.chord_at(start)[0]
        if first and last and first.root == last.root and first.third == last.third:
            out.append(f'The loop ends on {last.name} and begins on {first.name}: no pull into the repeat. '
                       'A dominant, a bVII or a suspended chord in the last bar leads home.')
        if len({c.name for _, _, c, _ in tl.harmony if c}) < 3 and tl.seconds > 40:
            out.append('Only two chords in the whole piece; fine for tension, thin for a theme.')
    if tl.seconds < 45 and score.beats and not score._loop_from:
        out.append(f'{tl.seconds:.0f} s is a short loop; players hear it repeat soon. 75-120 s suits exploration.')

    # Two busy parts in the same octave hide each other.
    homes = {name: np.median([n for e in ev for n in e.notes]) for name, ev in played.items() if ev and parts[name].role == 'line' and any(e.notes for e in ev)}
    names = list(homes)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = {e.occ for e in played[a]} & {e.occ for e in played[b]}
            if both and abs(homes[a] - homes[b]) < 3:
                same = {(e.beat, max(e.notes) % 12) for e in played[a]} & {(e.beat, max(e.notes) % 12) for e in played[b]}
                if len(same) < 0.5 * min(len(played[a]), len(played[b])):
                    out.append(f'{a} and {b} are different tunes in the same octave; move one or let them take turns.')
    return out

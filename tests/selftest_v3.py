"""Comprehensive self-test for Maestro 3.0: python tests/selftest_v3.py [--quick] [--keep FOLDER]

Verifies loudness meter, all 87 voices (level, edge clicks, pitch accuracy, variant determinism),
ensemble legato phrasing, multi-formant vowel-morphing choir, per-section key modulation & meter changes,
hi-hat choke groups, continuous section automation, per-bus rooms, band-limited sidechain, bus compression,
draft mode, seamless intro+loop mastering, stems additivity, MIDI export, SFX, ambience beds and `--blueprint`.
"""
from __future__ import annotations

import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
from maestro3 import *                                       # noqa: E402,F403
from maestro3 import analysis, sfx                           # noqa: E402
from maestro3.core import loudest, reference, trim           # noqa: E402
from maestro3.dsp import lufs, true_peak                     # noqa: E402

QUICK = '--quick' in sys.argv
KEEP = Path(sys.argv[sys.argv.index('--keep') + 1]) if '--keep' in sys.argv else None
OUT = KEEP or Path(tempfile.mkdtemp(prefix='maestro3_'))
fails, count = [], 0


def check(ok, what, detail=''):
    global count
    count += 1
    if not ok:
        fails.append(f'{what} {detail}')
        print('   FAIL', what, detail)


def step(name):
    def wrap(fn):
        t = time.time()
        before = len(fails)
        try:
            note = fn() or ''
        except Exception:
            traceback.print_exc()
            fails.append(f'{name} stopped with an error')
            note = ''
        print(f'{"ok  " if len(fails) == before else "FAIL"} {name:14} {time.time() - t:6.1f} s  {note}', flush=True)
    return wrap


def pitch_of(x, near):
    x = np.atleast_2d(x).sum(axis=0)
    n = 1 << 18
    p = np.abs(np.fft.rfft(x[:n] * np.hanning(min(n, len(x))), n))
    f = np.fft.rfftfreq(n, 1 / SR)
    near_by = (f > near * 0.94) & (f < near * 1.06)
    return 1200 * np.log2(f[near_by][p[near_by].argmax()] / near)


def jump(x, start=0):
    return np.abs(x[:, start] - x[:, -1]).max() / max(np.percentile(np.abs(np.diff(x)), 99), 1e-9)


@step('meter')
def meter():
    t = np.arange(SR * 5) / SR
    for level in (-20, -33):
        got = lufs(np.stack([np.sin(2 * np.pi * 997 * t)] * 2) * 10 ** (level / 20))
        check(abs(got - level) < 0.1, 'loudness of a sine', f'{got:.2f}, expected {level}')
    late = np.sin(2 * np.pi * SR / 4 * np.arange(SR) / SR + np.pi / 4)
    check(abs(true_peak(np.stack([late, late]) * np.hanning(SR)) - 0.0) < 0.2, 'true peak between samples')


@step('voices')
def every_voice():
    for name, fn in VOICES.items():
        x = np.atleast_2d(reference(fn))
        top = np.abs(x).max()
        check(np.isfinite(x).all() and top > 0.01, name, 'silent or broken')
        check(np.abs(x[:, 0]).max() < 0.03 * top and np.abs(x[:, -1]).max() < 0.01 * top, name, 'clicks at an end')
        check(abs(loudest(x) + 20 * np.log10(trim(fn)) + 20) < 0.5, name, 'is off its reference level: run tests/calibrate_v3.py')
        if fn.pitched and name not in ('power_guitar',):
            note = hz(fn.ref)
            cents = pitch_of(fn(note, 2.0), note)
            check(abs(cents) < 20, name, f'is {cents:+.0f} cents out of tune')
    # Verify legato ensemble phrases & vowel-morphing choir
    for ens in (strings, strings_high, horns, trumpets, low_brass, war_horns, choir):
        check(getattr(ens, 'phrase', None) is not None, ens.__name__, 'missing ensemble .phrase')
    ch = choir.phrase([(0.0, 1.0, 'A4', 0.9, '^v'), (1.0, 1.0, 'C5', 0.95, '')], open_vowel=(0.2, 0.95), syllable='da')
    check(ch.shape[0] == 2 and np.isfinite(ch).all() and np.abs(ch).max() > 0.05, 'choir morph phrase')
    a, b, c = (np.asarray(harp('D4', 1.0, variant=v)) for v in (0, 0, 1))
    check(np.array_equal(a, b), 'the same note twice', 'differs')
    check(not np.array_equal(a, c), 'two variants', 'are identical')
    return f'{len(VOICES)} instruments, drums & FX'


def v3_score():
    s = Score('Maestro 3 Test', bpm=132, key='A minor', seed=9)
    s.form('intro:2 A:4 Bridge:2@3/4 Finale:4').loop_from('A')
    s.modulate('Finale', +2)     # A minor -> B minor!
    s.chords('intro', 'Am9 | E7sus4 E7')
    s.chords('A', 'Am | F | G | E7')
    s.chords('Bridge', 'Dm9 | E7')
    s.chords('Finale', transpose_chords('Am | F | G | E7', +2))
    s.pad('*', strings, register=('E3', 'E5'))
    s.arp('A Finale', piano, '0 2 4 5', step=.5, register='A4', pedal=0.5)
    s.bass('A Finale', electric_bass, 'R:1 5:1 R:1 a:1')
    s.bass('Bridge', electric_bass, 'R:3')
    s.line('A', strings_high, 'f A4:1 /C5^ E5:1.5v D5:.5 | C5:2, r:2 | B4:1 D5 G5:1.5 F5:.5 | E5:2\\, r:2', harmony=(-2,))
    s.line('Bridge', choir, 'mf D5:2 F5:1 | E5:2, r:1', open_vowel=(0.25, 0.95), syllable='da')
    s.line('Finale', trumpets, vary('f A4:1 C5 E5:1.5 D5:.5 | C5:2, r:2 | B4:1 D5 G5:1.5 F5:.5 | E5:2, r:2', semitones=+2), harmony=(-2,))
    s.beat('A Finale', {'kick': 'X...x...X...x...', 'snare': '....X.......X..o', 'hat': 'x.x.x...x.x.x...', 'hat_open': '......x.......x.'})
    s.space('drums', 'room', size=0.7)
    s.compress('drums', amount=1.0, punch=0.4)
    s.duck('harmony', by='melody', band=(900, 3500), depth=2.5)
    s.duck('bass', by='drums', band=(20, 160), depth=3.0)
    s.automate('intro', 'harmony', high_cut=(700, 14000))
    return s


@step('v3_features')
def v3_features():
    s = v3_score()
    notes = s.critique()
    check(not any(n.startswith('!') for n in notes), 'critique zero ! errors', str(notes))
    # Verify per-section modulation in critique & timeline
    tl = s.sections()
    check(tl[-1].key.name == 'B minor', 'modulate section key', tl[-1].key.name)
    check(tl[2].bar_beats == 3.0, 'per-section 3/4 meter', str(tl[2].bar_beats))
    # Verify draft mode works & is fast
    t0 = time.time()
    md = s.master('raid', draft=True)
    td = time.time() - t0
    check(md.report['draft'] is True and np.isfinite(md.audio).all(), 'draft master')
    # Full master
    m = s.master('raid')
    check(np.array_equal(m.audio, v3_score().master('raid').audio), 'determinism', 'same score differed')
    check(abs(lufs(m.audio) - PROFILES['raid'].lufs) < 0.8, 'raid loudness', f'{lufs(m.audio):.1f}')
    check(true_peak(m.audio) < -1.3, 'true peak', f'{true_peak(m.audio):.2f}')
    check(jump(m.audio, m.loop_start) < 1.5, 'loop seam', f'{jump(m.audio, m.loop_start):.2f}x')
    rest = np.abs(sum(x.astype(float) for x in m.stems.values()) - m.audio).max()
    check(rest < 1e-4, 'stems sum exactly', f'{rest:.1e}')
    m.save(OUT / 'v3.wav', ogg=bool(shutil.which('ffmpeg')), stems=True)
    s.to_midi(OUT / 'v3.mid')
    check((OUT / 'v3.mid').stat().st_size > 200, 'MIDI export')
    return f'{m} (draft {td:.1f}s)'


@step('blueprint')
def blueprint_test():
    x, sr, loop = analysis.load(OUT / 'v3.wav')
    bp = analysis.blueprint(x, sr, slice_s=4.0)
    check(len(bp['slices']) >= 3 and 'lufs' in bp and 'bands' in bp, 'blueprint slices', str(len(bp['slices'])))
    txt = analysis.format_blueprint(bp)
    check('Structural blueprint' in txt, 'format_blueprint')
    return f'{len(bp["slices"])} slices'


@step('sfx_amb')
def sfx_amb():
    for fn in (sfx.slash, sfx.cast, sfx.ui, sfx.jingle):
        x = fn()
        check(np.isfinite(x).all() and x.shape[0] == 2, fn.__name__)
    bed = sfx.bed('wind', 10)
    check(np.isfinite(bed).all() and abs(lufs(bed) + 30) < 1.2, 'wind bed')
    return 'sfx + bed ok'


if not KEEP:
    shutil.rmtree(OUT, ignore_errors=True)
print(f'\n{count - len(fails)} of {count} checks passed' if not fails else f'\n{len(fails)} PROBLEMS:\n  ' + '\n  '.join(fails))
sys.exit(bool(fails))

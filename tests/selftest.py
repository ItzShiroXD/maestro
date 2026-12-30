"""Check that Maestro works on this computer: python tests/selftest.py [--quick] [--keep FOLDER]

Loudness meter, every voice, scores (loops, intros, one-shots, stems, MIDI, meters), every sound effect and
ambience bed, files with loop points, the analyzer, and the names Maestro 1.0 scripts use. It checks that the sound
is technically right; it cannot judge whether music is good.
"""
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
from maestro2 import *                                       # noqa: E402,F403
from maestro2 import analysis, sfx                           # noqa: E402
from maestro2.core import loudest, reference, trim           # noqa: E402
from maestro2.dsp import lufs, true_peak                     # noqa: E402

QUICK = '--quick' in sys.argv
KEEP = Path(sys.argv[sys.argv.index('--keep') + 1]) if '--keep' in sys.argv else None
OUT = KEEP or Path(tempfile.mkdtemp(prefix='maestro_'))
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
        print(f'{"ok  " if len(fails) == before else "FAIL"} {name:12} {time.time() - t:6.1f} s  {note}', flush=True)
    return wrap


def pitch_of(x, near):
    """Strongest partial close to `near`, in cents from it."""
    x = np.atleast_2d(x).sum(axis=0)
    n = 1 << 18
    p = np.abs(np.fft.rfft(x[:n] * np.hanning(min(n, len(x))), n))
    f = np.fft.rfftfreq(n, 1 / SR)
    near_by = (f > near * 0.94) & (f < near * 1.06)
    return 1200 * np.log2(f[near_by][p[near_by].argmax()] / near)


def jump(x, start=0):
    """Step across the loop point beside the usual step from sample to sample."""
    return np.abs(x[:, start] - x[:, -1]).max() / max(np.percentile(np.abs(np.diff(x)), 99), 1e-9)


@step('meter')
def meter():
    t = np.arange(SR * 5) / SR
    for level in (-20, -33):
        got = lufs(np.stack([np.sin(2 * np.pi * 997 * t)] * 2) * 10 ** (level / 20))
        check(abs(got - level) < 0.1, 'loudness of a sine', f'{got:.2f}, expected {level}')
    late = np.sin(2 * np.pi * SR / 4 * np.arange(SR) / SR + np.pi / 4)              # peaks between the samples
    check(abs(true_peak(np.stack([late, late]) * np.hanning(SR)) - 0.0) < 0.2, 'true peak between samples')


@step('voices')
def every_voice():
    for name, fn in VOICES.items():
        x = np.atleast_2d(reference(fn))
        top = np.abs(x).max()
        check(np.isfinite(x).all() and top > 0.01, name, 'silent or broken')
        check(np.abs(x[:, 0]).max() < 0.03 * top and np.abs(x[:, -1]).max() < 0.01 * top, name, 'clicks at an end')
        check(abs(loudest(x) + 20 * np.log10(trim(fn)) + 20) < 0.5, name, 'is off its reference level: run tests/calibrate.py')
        if fn.pitched and name not in ('power_guitar',):
            note = hz(fn.ref)
            cents = pitch_of(fn(note, 2.0), note)
            check(abs(cents) < 20, name, f'is {cents:+.0f} cents out of tune')
    a, b, c = (np.asarray(harp('D4', 1.0, variant=v)) for v in (0, 0, 1))
    check(np.array_equal(a, b), 'the same note twice', 'differs')
    check(not np.array_equal(a, c), 'two variants', 'are identical')
    return f'{len(VOICES)} instruments and drums'


def small(**kw):
    s = Score('Self Test', **{'bpm': 120, 'key': 'D minor', 'seed': 3, **kw})
    s.form('intro:1 A:4 B:4').loop_from('A')
    s.chords('intro', 'Dm9').chords('A B', 'Dm9 | Bbmaj7 | Gm7 | A7sus4 A7')
    s.pad('*', strings).bass('A B', bass_pluck, 'R')
    s.line('A', flute, f'mf D5:{s.beats:g} | F5 | G5 | E5')
    s.line('B', violin, f'f A5:{s.beats:g} | F5 | D5 | C#5', harmony=(-2,), echo=.2)
    s.beat('B', {'kick': 'x...x...x...x...'[:int(s.beats * 4)], 'hat': 'x.x.x.x.x.x.x.x.'[:int(s.beats * 4)]})
    return s


def read_midi(path):
    """Notes per track, by walking every event; raises if the file is malformed."""
    raw = Path(path).read_bytes()
    kind, tracks, ppq = struct.unpack('>HHH', raw[8:14])
    at, notes = 14, []
    for _ in range(tracks):
        assert raw[at:at + 4] == b'MTrk'
        end = at + 8 + struct.unpack('>I', raw[at + 4:at + 8])[0]
        at, held, n = at + 8, set(), 0

        def var():
            nonlocal at
            v = 0
            while True:
                b = raw[at]
                at += 1
                v = v << 7 | b & 127
                if b < 128:
                    return v
        while at < end:
            var()
            s = raw[at]
            at += 1
            if s == 255:
                at += 1
                size = var()
                at += size
            elif s >> 4 == 12:
                at += 1
            else:
                note = (s & 15, raw[at])
                at += 2
                if s >> 4 == 9:
                    held.add(note)
                    n += 1
                else:
                    held.discard(note)
        assert at == end and not held, 'hanging notes'
        notes.append(n)
    assert at == len(raw)
    return notes


@step('score')
def score():
    s = small()
    m = s.master('explore')
    seconds = m.audio.shape[1] / SR
    check(np.array_equal(m.audio, small().master('explore').audio), 'the same score twice', 'differs')
    check(abs(lufs(m.audio) - PROFILES['explore'].lufs) < 0.7, 'loudness', f'{lufs(m.audio):.1f}')
    check(true_peak(m.audio) < -1.3, 'true peak', f'{true_peak(m.audio):.2f}')
    check(abs(seconds - m.loop_start / SR - 16.0) < 0.01, 'loop length', f'{seconds - m.loop_start / SR:.3f} s, expected 16')
    check(jump(m.audio, m.loop_start) < 1.5, 'loop point', f'jumps {jump(m.audio, m.loop_start):.1f}x')
    rest = np.abs(sum(x.astype(float) for x in m.stems.values()) - m.audio).max()
    check(rest < 1e-4, 'stems', f'do not add up to the mix ({rest:.1e})')
    m.save(OUT / 'song.wav', ogg=bool(shutil.which('ffmpeg')), stems=True)
    for file in OUT.glob('song.*'):
        if file.suffix in ('.wav', '.ogg'):
            x, sr, loop = analysis.load(file)
            check(loop and abs(loop[0] - m.loop_start) <= 1 and abs(loop[1] - m.audio.shape[1]) <= 1, file.name, f'loop points {loop}')
    notes = read_midi(s.to_midi(OUT / 'song.mid'))
    check(len(notes) == len(s.parts) + 1 and min(notes[1:]) > 0, 'MIDI', f'{notes}')
    return str(m)


@step('forms')
def forms():
    s = small()
    end = s.master('victory', loop=False, tail=2.0)
    check(abs(end.audio.shape[1] / SR - 20.0) < 0.2, 'one-shot length', f'{end.audio.shape[1] / SR:.2f}')
    check(np.abs(end.audio[:, -200:]).max() < 0.002 and not end.loop, 'one-shot', 'does not fade to nothing')
    part = s.master('explore', only='B')
    check(abs(part.audio.shape[1] / SR - 8.0) < 0.01, "only='B'", f'{part.audio.shape[1] / SR:.2f} s')
    alone = s.master('explore', solo=['flute'])
    check(set(k for k, v in alone.stems.items() if np.abs(v).max() > 1e-6) == {'melody'}, 'solo', str(list(alone.stems)))

    def seconds(m):
        return (m.audio.shape[1] - m.loop_start) / SR
    check(abs(seconds(small(meter='6/8').master('calm')) - 12.0) < 0.01, '6/8', 'has the wrong length')
    straight, swung = (small(swing=x).events()['drums'] for x in (0, 1))
    moved = {round(b.beat - a.beat, 3) for a, b in zip(straight, swung)}
    check(moved == {0.0, 0.167}, 'swing', str(moved))
    check(abs(seconds(small().tempo('B', 60).master('calm')) - 24.0) < 0.01, 'tempo change', 'has the wrong length')
    for bad, word in ((lambda: small().line('A', flute, 'D5:3 | F5 | G5 | E5').events(), 'bar 1'),
                      (lambda: small().chords('A', 'Dq7'), 'Dq7'), (lambda: small().beat('A', {'kik': 'x...'}), 'kik')):
        try:
            bad()
            check(False, 'a mistake in the score', f'({word}) went unnoticed')
        except (ValueError, KeyError) as e:
            check(word in str(e), 'the error message', f'does not name {word!r}: {e}')


@step('effects')
def effects():
    options = {'hit': sfx.MATERIALS, 'footstep': sfx.SURFACES, 'cast': sfx.ELEMENTS, 'impact': sfx.ELEMENTS, 'jingle': sfx.JINGLES,
               'ui': ('move', 'confirm', 'cancel', 'error'), 'pickup': ('coin', 'heart'), 'shot': ('laser', 'bow', 'cannon', 'bullet', 'orb')}
    made = 0
    for name, fn in sfx.EFFECTS.items():
        for choice in [()] if QUICK or name not in options else [(o,) for o in options[name]]:
            x, label = fn(*choice), f'{name} {" ".join(choice)}'
            level, top = np.abs(x).max(axis=0), np.abs(x).max()
            made += 1
            check(np.isfinite(x).all() and x.shape[0] == 2, label, 'is broken')
            check(level[0] < 0.01 * top and level[-1] < 0.004 * top, label, 'clicks at an end')
            quiet, peak = sfx.ROLES[fn.role]
            check(loudest(x) > quiet - 6 and true_peak(x) < peak + 0.3, label, f'level {loudest(x):.1f} LUFS, peak {true_peak(x):.1f}')
            if name in ('slash', 'hit', 'clash', 'shield_block', 'explosion', 'shot', 'cast', 'impact', 'footstep', 'land', 'ui', 'pickup'):
                check(np.argmax(level > top * 0.1) < 0.030 * SR, label, f'starts {np.argmax(level > top * 0.1) / SR * 1000:.0f} ms late')
    a, b, c = sfx.slash(variant=1), sfx.slash(variant=1), sfx.slash(variant=2)
    check(np.array_equal(a, b) and not np.array_equal(a, c), 'variants', 'are not repeatable takes')
    return f'{made} sounds'


@step('ambience')
def ambience():
    kinds = ('wind', 'rain', 'cave') if QUICK else sfx.BEDS
    for kind in kinds:
        x = sfx.bed(kind, 12)
        check(np.isfinite(x).all() and jump(x) < 1.6, kind, f'jumps {jump(x):.1f}x at the loop')
        check(abs(lufs(x) + 30) < 1, kind, f'{lufs(x):.1f} LUFS')
    return f'{len(kinds)} beds'


@step('1.0 scripts')
def old_names():
    import maestro_engine as one
    for name in ('strings', 'spicc', 'celesta', 'harp', 'piano', 'bass_pluck', 'flute', 'choir', 'horn'):
        x = getattr(one, name)(one.hz('D4'), 0.8)
        check(x.ndim == 1 and x.flags.writeable, name, 'is not a plain mono array')
    mix = one.Mix(4.0)
    mix.add(one.strings(one.hz('D3'), 2.0), 3.0, 0.5, -0.2, 0.4)
    mix.add(one.drum(70.0), 0, 0.6)
    check(mix.finish(tail=2.8, rms_db=-18, ceiling=.66, air=8.5, damp=4200).shape == (4 * SR, 2), 'Mix.finish', 'shape')


@step('analyzer')
def analyzer():
    file = OUT / 'song.wav'
    x, sr, loop = analysis.load(file)
    m = analysis.measure(x, sr, loop, 'explore')
    check(np.isfinite(m['bands']).all() and m['clipped_samples'] == 0, 'measure')
    analysis.table(m), analysis.notes(m)
    check('flat-topped' in ' '.join(analysis.notes(analysis.measure(np.clip(x * 8, -1, 1), sr, loop, 'explore'))), 'clipping', 'went unnoticed')
    analysis.compare(file, file, OUT / 'compare')
    check((OUT / 'compare' / 'alternating.wav').exists(), 'compare', 'wrote nothing')
    if shutil.which('ffmpeg'):
        told = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', str(file), '-af', 'ebur128=peak=true', '-f', 'null', '-'],
                              capture_output=True, text=True, encoding='utf-8', errors='replace').stderr
        theirs = float(re.findall(r'I:\s+(-?[\d.]+) LUFS', told)[-1])
        check(abs(theirs - m['lufs']) < 0.2, 'loudness beside ffmpeg', f'{m["lufs"]:.2f} and {theirs:.2f}')
        return f'{m["lufs"]:.2f} LUFS here, {theirs:.1f} in ffmpeg'
    return 'ffmpeg not found: OGG export and the cross-check were skipped'


if not KEEP:
    shutil.rmtree(OUT, ignore_errors=True)
print(f'\n{count - len(fails)} of {count} checks passed' if not fails else f'\n{len(fails)} PROBLEMS:\n  ' + '\n  '.join(fails))
sys.exit(bool(fails))

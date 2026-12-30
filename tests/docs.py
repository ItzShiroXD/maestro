"""Keep the references true: python tests/docs.py [--write]

--write rebuilds references/voices.md and the tables in references/sound_effects.md from maestro3.
Without it, checks that they are up to date and runs every Python example in the documentation.
"""
import inspect
import os
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import maestro3 as m                                 # noqa: E402
from maestro3 import sfx                             # noqa: E402

GROUPS = {
    'Strings': 'strings strings_high tremolo spicc pizz violin viola cello',
    'Winds and brass': 'flute panflute ocarina whistle clarinet oboe bassoon horn trumpet horns trumpets low_brass brass_stab war_horns',
    'Voices and organ': 'choir singer organ',
    'Keys and plucked': 'piano harp guitar harpsichord koto bass_pluck electric_bass epiano',
    'Bells, bars and glass': 'celesta glockenspiel music_box kalimba marimba vibraphone handpan chimes bell glass',
    'Synths and electric': 'pad glass_pad pluck_synth synth_arp synth_bass sub lead lead_guitar power_guitar chip chip_tri',
    'Drums and percussion': 'kick snare brush clap snap rim hat ride cymbal tom drum taiko timpani frame_drum hand_drum shaker '
                            'tambourine sleigh_bells triangle woodblock claves anvil gong',
    'Effects inside music': 'cymbal_swell reverse_cymbal riser sub_drop boom cinematic_drop braam heartbeat waterphone cluster'}
HEAD = """# Voices

<!-- written by tests/docs.py from the code; change the docstrings instead -->

All {n} voices in Maestro 3.0 are levelled against each other: at `level=0` and `vel=.8` they arrive equally strong in
their role. Ranges are where the instrument is believable; `critique()` reports notes outside. Every pitched voice takes
`vel` 0-1 (softer is also darker) and `variant` (another take of the same note; `Score` rotates takes automatically).

Voices marked with **legato** perform whole phrases continuously with slurs, pitch-tracked wavetables, breaths, marcato
(`^`), scoops/rips (`/`), falls (`\\`) and vibrato blooms (`v`) — including both solo instruments (`violin`, `cello`,
`flute`, `oboe`, `clarinet`, `horn`, `trumpet`, `singer`, `lead`, `lead_guitar`) and full orchestral sections (`strings`,
`strings_high`, `horns`, `trumpets`, `low_brass`, `war_horns`, `choir`).

`power_guitar` adds its own fifth: give it single notes with `.bass(...)`, never chords with `.pad(...)`.
"""


def settings(fn, skip=()):
    out = []
    for k, p in inspect.signature(getattr(fn, '__wrapped__', fn)).parameters.items():
        if k in ('f', 'vel', 'variant', 'rng', 'seed', 'kw', *skip):
            continue
        d = p.default
        out.append(k if d is inspect.Parameter.empty else f'{k}={d!r}')
    return ', '.join(out)


def told(fn):
    return (inspect.getdoc(getattr(fn, '__wrapped__', fn)) or '').split('\n')[0]


def voices():
    listed = [v for names in GROUPS.values() for v in names.split()]
    assert sorted(listed) == sorted(m.VOICES), set(listed) ^ set(m.VOICES)
    text = HEAD.format(n=len(listed))
    for title, names in GROUPS.items():
        text += f'\n## {title}\n\n| Voice | Range | Character | Settings |\n|---|---|---|---|\n'
        for v in names.split():
            fn = m.VOICES[v]
            span = f'{fn.low}-{fn.high}' if getattr(fn, 'pitched', False) else ''
            leg = ' *(legato)*' if getattr(fn, 'phrase', None) else ''
            text += f"| `{v}` | {span} | {told(fn)}{leg} | {('`' + settings(fn, ('dur',)) + '`') if settings(fn, ('dur',)) else ''} |\n"
    return text


def effects(text):
    rows = '| Recipe | What | Settings |\n|---|---|---|\n'
    for name, fn in sfx.EFFECTS.items():
        if fn.__module__ == 'maestro3.sfx':
            rows += f"| `{name}` | {told(fn)} | {('`' + settings(fn) + '`') if settings(fn) else ''} |\n"
    rows += ('\nMaterials: ' + ' '.join(sfx.MATERIALS) + '.  \nElements: ' + ' '.join(sfx.ELEMENTS) + '.  \nSurfaces: '
             + ' '.join(sfx.SURFACES) + '.  \nJingles: ' + ' '.join(sfx.JINGLES) + '.\n')
    text = re.sub(r'<!-- recipes -->.*?<!-- /recipes -->', lambda _: f'<!-- recipes -->\n{rows}<!-- /recipes -->', text, flags=re.S)
    return re.sub(r'<!-- beds -->.*?<!-- /beds -->', lambda _: f"<!-- beds -->{' '.join(sfx.BEDS)}<!-- /beds -->", text, flags=re.S)


def demo():
    """A small score the short examples can lean on."""
    s = m.Score('Demo', bpm=200, key='C minor')
    s.form('A:8 B:8')
    s.chords('*', 'Cm | Ab | Bb | G7')
    s.line('*', m.flute, 'mf C5:2 D5 | Eb5:4 | F5:2 D5 | B4:4')
    s.pad('*', m.strings)
    s.arp('*', m.harp)
    s.bass('*', m.bass_pluck)
    s.beat('*', {'kick': 'x...', 'heartbeat': 'x...............'})
    return s


def main():
    voice_file, sfx_file = ROOT / 'references' / 'voices.md', ROOT / 'references' / 'sound_effects.md'
    wanted = {voice_file: voices(), sfx_file: effects(sfx_file.read_text(encoding='utf-8'))}
    if '--write' in sys.argv:
        for p, text in wanted.items():
            p.write_text(text, encoding='utf-8', newline='\n')
        print('tables written')
        return 0
    bad = 0
    for p, text in wanted.items():
        if not p.exists() or p.read_text(encoding='utf-8') != text:
            bad += 1
            print(f'FAIL {p.name} is out of date: run python tests/docs.py --write')
    os.chdir(tempfile.mkdtemp(prefix='maestro_docs_'))
    for p in [ROOT / 'SKILL.md', *sorted((ROOT / 'references').glob('*.md'))]:
        text = p.read_text(encoding='utf-8')
        for link in re.findall(r'\]\(([^)#:]+)\)', text):
            if not (p.parent / link).exists():
                bad += 1
                print(f'FAIL {p.name}: broken link {link}')
        shared = {}
        for i, block in enumerate(re.findall(r'```python\n(.*?)```', text, flags=re.S), 1):
            space = {**vars(m), 'sfx': sfx, 's': demo(), **shared}
            t = time.time()
            try:
                exec(compile(block, f'{p.name} example {i}', 'exec'), space)
                print(f'ok   {p.name} example {i}  {time.time() - t:.1f} s', flush=True)
            except Exception:
                bad += 1
                print(f'FAIL {p.name} example {i}')
                traceback.print_exc()
    print('PASS' if not bad else f'{bad} problems')
    return bad


if __name__ == '__main__':
    raise SystemExit(min(main(), 1))

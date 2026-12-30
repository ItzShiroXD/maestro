"""Shared by the examples: find the engine, print the plan and the critique, then render into ./out."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else HERE / 'out'


def finish(score, profile, stems=False, **settings):
    print(score)
    for line in score.critique():
        print(' -', line)
    if '--plan' in sys.argv:            # only look at the plan
        return None
    name = score.title.lower().replace(' ', '_').replace("'", '')
    master = score.master(profile, **settings)
    print(master)
    master.save(OUT / f'{name}.wav', ogg=True, stems=stems)
    score.to_midi(OUT / f'{name}.mid')
    return master

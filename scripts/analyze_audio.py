"""Measure music and sound effects, extract a structural reference blueprint, draw spectrograms,
or compare two versions at equal loudness.

    python analyze_audio.py track.ogg --as raid --picture out/
    python analyze_audio.py reference.mp3 --blueprint
    python analyze_audio.py sfx/*.wav --as sfx
    python analyze_audio.py --compare old.ogg new.ogg --as boss --out comparison/
    python analyze_audio.py track.wav --json

Roles: ambient calm explore town tension battle boss raid victory sfx.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from maestro3.analysis import blueprint, compare, format_blueprint, load, measure, notes, picture, table  # noqa: E402
from maestro3.profiles import PROFILES  # noqa: E402

OLD_NAMES = {'exploration': 'explore', 'ambience': 'ambient'}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='*')
    ap.add_argument('--as', '--target', dest='role', choices=[*PROFILES, 'sfx', *OLD_NAMES], help='what the sound is for')
    ap.add_argument('--picture', metavar='FOLDER', help='save a spectrogram, loudness curve and band balance per file')
    ap.add_argument('--blueprint', action='store_true', help='extract structural pacing, energy and spectral blueprint')
    ap.add_argument('--slice', type=float, default=10.0, help='slice length in seconds for --blueprint (default 10)')
    ap.add_argument('--compare', nargs=2, metavar=('A', 'B'), help='two versions of the same piece')
    ap.add_argument('--names', nargs=2, default=['A', 'B'], help='labels for --compare')
    ap.add_argument('--out', default='comparison', help='folder for --compare')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()
    role = OLD_NAMES.get(args.role, args.role)

    if args.compare:
        result = compare(*args.compare, args.out, role, tuple(args.names))
    elif args.blueprint:
        files = [Path(p) for pattern in args.files for p in (sorted(glob.glob(pattern)) or [pattern])]
        if not files:
            ap.error('name at least one file')
        result = {}
        for path in files:
            x, sr, _ = load(path)
            result[str(path)] = bp = blueprint(x, sr, slice_s=args.slice)
            if not args.json:
                print(f'\n== {path}\n{format_blueprint(bp)}')
        if args.json:
            print(json.dumps(result, indent=1))
        return 0
    else:
        files = [Path(p) for pattern in args.files for p in (sorted(glob.glob(pattern)) or [pattern])]
        if not files:
            ap.error('name at least one file')
        result = {}
        for path in files:
            x, sr, loop = load(path)
            result[str(path)] = m = measure(x, sr, loop, role)
            if args.picture:
                picture(Path(args.picture) / path.stem, (path.name, x, sr, m))
    if args.json:
        print(json.dumps(result, indent=1))
        return 0
    for name, m in result.items():
        print(f'\n== {name}\n{table(m)}')
        for line in notes(m):
            print('  ! ' + line)
    if args.compare:
        print(f'\nMatched files, alternating.wav and comparison.png are in {Path(args.out).resolve()}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

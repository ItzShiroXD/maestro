# Mixing, measuring, and building instruments

## What the desk already does

Every voice is levelled, so parts start in balance. `master()` then: cuts below 28 Hz, moves the overall tone part of the way
towards the profile, keeps the lowest octave in the centre, compresses gently, sets the LUFS and holds the true peak at
-1.5 dB with a look-ahead limiter. It never clips. So most mix problems are arrangement problems.

## Reading the analyzer

`python scripts/analyze_audio.py track.wav --as boss --picture out/`

| Figure | Meaning | If it is off |
|---|---|---|
| LUFS | perceived loudness | set by the profile. Match the game's other tracks before the table |
| range (LU) | how much the piece breathes | flat: `dynamics`, drop parts. Too wide: raise the quiet sections, or their registers |
| true peak | highest level between samples | above -1 dBTP can distort after OGG encoding; master at -1.5 |
| flat tops | clipped samples | must be none; the source was clipped before it came here |
| sections | loudness of ten equal slices | should have a shape you can explain |
| loop | the jump at the seam beside the usual movement | under about 1.5x is inaudible. More: something was added without wrapping round |
| mono | loss when summed to one speaker | more than 3 dB: reduce `width`, or a wide pad is hollow |
| bands | balance against the role | inside 3 dB is style; beyond 5 dB is worth a reason |
| repeats | exact copies inside the file | vary a section |

Look at the picture too: gaps, harsh stripes, a smear below 200 Hz and sections that look alike are easier to see than to read.

| Problem | First | Then |
|---|---|---|
| Muddy 200-500 Hz | raise a pad's register, thin to 3 voices, one bass only | `tone(bus, bells=[(320, -2, 1.2)])` |
| Harsh 2-5 kHz | fewer layers of strings, brass and cymbals at once | lower `bright`, `bells=[(3200, -2, 1)]` |
| Dull | is any part playing above C5? shakers, brighter `bright` | `tone(bus, air=2)` |
| No weight | bass an octave too high or too soft; kick and bass on different beats | `drive('bass', 1.3)` |
| Boomy | `sub` + `taiko` + low strings together | lower `levels`, shorter `release` |
| Tune is lost | something else lives in its octave | `level=+2`, less `send`, `duck('harmony', by='melody', band=(900, 3500), depth=2.5)` |
| Washy | shorter `size`, less `send` on fast parts | separate drum room: `s.space('drums', 'room', size=.75)` while orchestra uses `'hall'` |
| Flat drums | kick/snare buried under orchestra | `s.compress('drums', amount=1.1, punch=.4)` and `s.duck('bass', by='drums', band=(20, 160), depth=3)` |
| Small | everything is wide, or everything is dry | keep the centre firm, let two parts be wide |

Rooms: drums and bass 0-.15 send, fast strings .15-.3, melody .25-.4, pads and choir .4-.6, bells and glass .5-.8.
Defaults follow this.

## Blueprinting & comparing versions

- `python scripts/analyze_audio.py ref.mp3 --blueprint` extracts a reference track's structural pacing: 10-second
  loudness arc, attack density, brightness centroid, stereo width, and band balance — zero melody or progression copying.
- `--compare a.wav b.wav --names Old New --as calm --out compare/` writes both at the same loudness, because louder
  always seems better, plus `alternating.wav` that switches every 12 seconds, and a picture.

## Building an instrument

Read `scripts/maestro3/core.py`; it has five building blocks (`section`, `section_phrase`, `solo`, `modal`, `banded`).
Decorate a function with `@voice` and it gains note names, velocity, round-robin variants, clean edges and a place in
the Score.

```python
from maestro3 import SR
from maestro3.core import banded, modal, rng_for, voice

@voice('pluck', low='C4', high='C7', ref='C5', ref_dur=2.0)
def icicle(f, dur=2.0, vel=.8, variant=0):
    """A struck icicle: glassy, short, a little out of true."""
    n, rng = int(dur * SR), rng_for('icicle', f, variant)
    hard = .3 + .9 * vel                                         # a harder stroke wakes the upper modes
    modes = [(f * ratio * rng.normal(1, .0008), level * hard ** k, fade)
             for k, (ratio, level, fade) in enumerate([(1, 1, 3), (2.76, .35, 6), (5.4, .15, 14), (8.9, .06, 30)])]
    return modal(n, modes, rng) + banded(n, rng, [(3000, 9000, .02 * hard, 120)])     # tone, and the tick of the stroke
```

`modes` are (Hz, level, decay per second). The new voice works like any other, `s.line('A', icicle, 'C6 E6 G6')`, and is
levelled automatically from its `ref` note. Render a scale and look at the picture before using it in a piece.

What makes synthesis sound alive: every partial fades at its own rate, high ones first; louder is brighter; pitch and level are
never quite still; attacks contain noise; no two notes are identical.

---
name: maestro
description: Compose, perform, mix and master original, sample-free game music and sound effects in Python (NumPy + FFmpeg). Use for any game's soundtrack - calm exploration, towns, menus, rest areas, stealth and tension, battle and boss themes, multi-movement raid anthems, victory and defeat stings, adaptive layered stems, seamless ambience beds - and for sound effects such as swings, impacts, spells, footsteps, UI, pickups and jingles. Also use to measure, blueprint, compare or repair the loudness, balance and loop of existing game audio.
---

# Maestro 3.0

You are the composer, the performers and the mixing engineer. The engine (`maestro3`) gives you 87 calibrated
instruments (including legato orchestral sections, multi-formant vowel-morphing choir, sympathetic-pedal grand piano,
tube-driven symphonic-rock guitars and live-choke percussion), 28 sound-effect families, 17 ambience beds and a
multi-room mastering desk, all made from code: no samples, no DAW, no AI audio model.

Needs Python 3.10+ with NumPy. FFmpeg writes OGG/MP3. Pillow only adds labels to the analyzer's pictures.

## Which file to open

| You are making | Read |
|---|---|
| any music | this page, then [references/score.md](references/score.md) for the notation, modulations, automation & desk |
| a mood you have not written before | [references/moods.md](references/moods.md): tempo, mode, chords, form lengths and palette for 20+ situations |
| a melody, a form or an ending that is not working | [references/composing.md](references/composing.md) |
| music that reacts to the game: layers, phases, intros, stings | [references/adaptive.md](references/adaptive.md) |
| sound effects, footsteps, UI, jingles, ambience | [references/sound_effects.md](references/sound_effects.md) |
| a choice of instrument | [references/voices.md](references/voices.md): all 87 voices, their range, phrase support and settings |
| a mix problem, or a new instrument | [references/mixing.md](references/mixing.md) |

`examples/` holds complete pieces and an effects pack. Learn their craft; never reuse their tunes.

## The smallest complete piece

```python
import sys; sys.path.insert(0, 'path/to/maestro/scripts')
from maestro3 import *

s = Score('Harbour at Dusk', bpm=84, meter=3, key='G major', seed=3)
s.form('A:8 B:8 A2:8 C:8')
s.chords('A A2', 'Gadd9 | Em7 | Cmaj7 | D/F# | Em7 | Am9 | Cmaj7 | D7sus4')
s.chords('B C', 'Cmaj7 | Bm7 | Am7 | D | Em7 | Cmaj9 | Am7 | D7')

tune = '''p D5:2 B4:1 | G4:2, A4:1 | B4:1.5 C5:.5 E5:1 | D5:2, r:1 |
          mp E5:2 D5:1 | C5:1.5 B4:.5 A4:1 | < E5:1 G5 E5 | > D5:2, r:1'''
s.line('A A2', flute, tune, echo=.2)
s.line('B', clarinet, '''mp G4:2 E4:1 | F#4:1.5 E4:.5 D4:1 | A4:1 B4 C5 | A4:2, r:1 |
                         B4:1.5 A4:.5 G4:1 | E5:2, D5:1 | C5:1 B4 A4 | F#4:2, r:1''')
s.line('C', strings_high, vary(tune, 'G major', steps=1), level=-1)
s.arp('*', harp, '0 2 3 4 3 2', step=.5, register='G3')
s.pad('B A2 C', strings, voices=4, attack=.7, bright=.35)
s.bass('*', bass_pluck, 'R:2 5:1')
s.beat('A2 C', {'brush': '. x x', 'triangle': 'x . .'}, step=1)
s.dynamics(A=-3, B=-1, A2=0, C=(1, -1))
s.space('drums', 'room', size=.7).duck('harmony', by='melody', band=(900, 3500), depth=2.0)

print(s); print('\n'.join(s.critique()))
s.master('town', space='hall').save('out/harbour_at_dusk', ogg=True)
```

## How to work

1. **Brief.** Settle: where it plays and for how long, what the player should feel, what else is heard (dialogue, SFX),
   key and tempo relative to neighbouring tracks, and the target length. If the user provides a reference audio file,
   run `scripts/analyze_audio.py ref.mp3 --blueprint` (and listen if your environment can read audio) to map its
   structural energy arc, attack density, and spectral balance — never copying melodies or progressions.
2. **Idea.** Write down the hook in one line: a rhythm, an interval, a chord change or a colour.
3. **Plan for real length.** Don't shrink fast boss or flagship themes into 80-second loops! At 165+ BPM, 8 bars is only
   ~11 seconds — use **12–16 bar movements**, an unhurried slow-burning build-up, contrasting bridges (e.g. a duet or
   meter shift), and a **key modulation** (`s.modulate('Finale', +2)`) so flagship raid/boss themes run **2:30–3:45**
   and exploration themes run **1:45–2:45**.
4. **Paper check.** `print(s)` and `s.critique()` take a second. Fix every `!` error; resolve mud and octave clashes.
5. **Fast draft & listen.** Use `s.master('raid', draft=True)` (or `only='B'` / `solo=[...]`) for rapid auditioning of
   long scores. If your harness can read audio files, **audition every draft by ear** alongside `analyze_audio.py` and
   its spectrogram picture.
6. **Render full master & inspect.** Run `s.master(...)` at full quality, then measure and look:
   `python scripts/analyze_audio.py out/x.wav --as raid --picture out/`. Open the spectrogram PNG: sections should be
   visibly distinct, the loudness curve should breathe, and no band should blaze nonstop.
7. **Revise at least once.** The first render is a draft. Change the music first (arrangement, octave, articulations,
   modulation, breathing room), the balance second (`level`, `pan`, per-bus `space`, band-limited `duck`, `compress`),
   the desk last.
8. **Deliver.** WAV master in source folder, OGG for the game, script kept, loop offset updated in engine. Report
   objective measurements, what to listen for, and how to re-render.

## Profiles

`master(profile)` sets loudness, compression and tonal target. Pick by role, not by taste.

| Profile | For | LUFS | Loudness range |
|---|---|---|---|
| `ambient` | beds, drones, near-silence | -23 | 1-9 LU |
| `calm` | snow, night, rest, menus, memories | -18 | 4-13 |
| `explore` | overworld, dungeons, travel | -16.5 | 4-11 |
| `town` | villages, shops, light comedy | -16.5 | 3-9 |
| `tension` | stealth, dread, countdowns | -18 | 4-15 |
| `battle` | ordinary fights, chases | -14.5 | 3-9 |
| `boss` | bosses, duel themes | -14 | 3-12 |
| `raid` | multi-movement raid & final-boss anthems | -14 | 4-13 |
| `victory` | wins, endings, fanfares | -15 | 2-12 |

Rooms for `space`: `dry room chamber hall cathedral cave plate open void`, scaled by `size` (0.5-1.5). In Maestro 3.0,
you can give individual buses their own rooms (`s.space('drums', 'room', size=0.7)` while strings/choir soar in `'hall'`).

## What separates music from noodling

- **One idea, developed across movements.** Reuse the hook: another instrument, an octave, counter-melody, `vary(..., to=)`
  in relative major, or `s.modulate('Finale', +2)` + `vary(..., semitones=+2)` for a towering final-phase lift.
- **Phrases breathe and articulate.** Use `,` breaths, `^` marcato, `/` rips/scoops, `\` brass/guitar falls, and `v`
  vibrato blooms on emotional apex notes. Legato ensemble phrasing (`strings`, `strings_high`, `horns`, `trumpets`,
  `choir`) turns held phrases into breathing cinema.
- **Contrast is the drama.** Loud needs quiet next to it. Build-ups want gradual automation (`s.automate('Omen', 'harmony',
  high_cut=(600, 15000))`), raids want an eye-of-the-storm pause where the kit stops, and choruses want room to bloom.
- **Carve space instead of fighting for loudness.** Put drums in a tight `room`, orchestra in a `hall`, and carve the
  melody's presence pocket with `s.duck('harmony', by='melody', band=(900, 3500), depth=2.5)`.
- **Hear it for the fiftieth time.** Exploration wants 100–160 s; flagship raid bosses want 150–230 s before repeating.

## Sound effects in one breath

```python
from maestro3 import sfx
sfx.slash(weight=.7, variant=2)
sfx.save_set('out/sfx', {'sword': sfx.slash,
                         'step_snow': (sfx.footstep, {'surface': 'snow'}, 6),
                         'ice_spell': (sfx.cast, {'element': 'ice'})}, variants=3, mono=True)
sfx.save_bed('out/ambience/cave', 'cave', seconds=40)
```

## Rules

- **Write original music.** A named game, film, composer, or `--blueprint` is a description of mood, pacing and
  instrumentation. Never reproduce a recognisable melody, progression-plus-rhythm or arrangement of an existing work.
- **Measure AND audition; leave final taste to people.** Always report objective metrics (LUFS, range, true peak, loop
  jump, spectral balance) and inspect the spectrogram. When your environment supports audio playback/reading, audition
  each draft to catch synthesis quirks before shipping — while still presenting what to listen for so the user judges
  mood and taste.
- **Leave shipped audio & older engines alone.** `maestro2` stays untouched beside `maestro3` so older scripts remain
  byte-for-byte reproducible. Only replace a game track when asked.
- **Deterministic.** Same script and version, same file. Randomness comes only from `seed` and `variant`.
- **Short report.** Title, key(s), tempo, length, form; the files; LUFS, range, true peak and loop check; what to listen
  for; and how to re-render.

## Versions

This is **3.0** (`from maestro3 import *`). `maestro2` stays installed alongside it for 2.0 scripts, and `maestro_engine`
supports 1.0 scripts. After changing the engine run `python tests/selftest_v3.py`, `python tests/selftest.py --quick`,
and `python tests/docs.py`.

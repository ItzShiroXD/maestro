# Maestro 3.0

An agent skill that composes, performs, mixes and masters original game music and sound effects in Python (NumPy + FFmpeg).
No samples, no DAW, no AI audio model: every instrument, legato ensemble, room, dynamic EQ and master limiter is code.

- **Music (`maestro3`)**: 87 calibrated instruments, legato orchestral sections (`strings`, `strings_high`, `horns`,
  `trumpets`, `low_brass`, `war_horns`, `choir`), vowel-morphing choir with syllables, sympathetic-pedal grand piano,
  tube-driven symphonic-rock guitars, hi-hat chokes, per-section key modulations & meter changes, continuous bus
  automation, per-bus reverb rooms, band-limited sidechain (dynamic EQ), bus compression and fast `draft=True` previews.
- **Sound effects (`maestro3.sfx`)**: 28 families (swings, hits, spells, steps, doors, UI, pickups, jingles) in as many
  variants as needed, plus 17 seamless ambience beds.
- **Checks (`analyze_audio.py`)**: score `critique()` before rendering, role-based LUFS/spectral/loop analysis,
  spectrograms, `--blueprint` structural pacing extraction from references, and equal-loudness A/B `--compare`.
- **Backward compatibility**: `maestro2` stays untouched alongside `maestro3`, so existing 2.0 scripts still reproduce
  their shipped audio byte for byte.

## Install

Copy this folder to the place your agent reads skills from (`~/.gemini/config/skills/maestro`, `~/.claude/skills/maestro`,
`~/.codex/skills/maestro`, or `<project>/.agents/skills/maestro`). Needs Python 3.10+ and `pip install numpy`; FFmpeg for
OGG/MP3; Pillow only for labels in analyzer pictures.

```
python tests/selftest_v3.py             # test Maestro 3.0 (all 87 voices + v3 features)
python tests/selftest.py --quick        # test Maestro 2.0 compatibility
python tests/docs.py                    # verify reference tables and doc examples
```

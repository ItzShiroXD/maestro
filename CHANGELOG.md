# Changelog

## 3.0 (2026-12-30)

A new engine, `maestro3`, installed alongside the untouched `maestro2` (and `maestro-v1` bridge) so earlier scripts
still reproduce their shipped audio byte for byte.

**Expressive synthesis & new voices (87 total)**
- **Ensemble legato phrasing**: `strings`, `strings_high`, `horns`, `trumpets`, `low_brass`, `war_horns` and `choir`
  now perform continuous multi-player phrases (`.phrase`) with smooth bow/breath transitions instead of re-attacking
  every note from silence.
- **Pitch-tracked wavetables**: `solo()` and `section_phrase()` crossfade a half-octave wavetable bank across a phrase's
  pitch span so wide leaps stay full in the lows and clean in the highs.
- **Alive raid choir**: `choir` spreads vocal-tract formants across singer groups, supports smooth vowel morphing
  (`open_vowel=(0.25, 0.95)`) and optional consonant onsets (`syllable='da'|'ta'|'ra'|'la'|'ma'|'sa'`).
- **Grand piano & rock realism**: `piano` adds sympathetic sustain-pedal resonance (`pedal=0.45`) and undamped strings
  above C6; `lead_guitar` and `power_guitar` use 4x-oversampled asymmetric tube saturation with amp sag, pick bite,
  palm-mute thump and a cached 4x12 cabinet IR.
- **Six new calibrated voices**: `strings_high`, `brass_stab`, `war_horns`, `electric_bass`, `synth_arp`, `cinematic_drop`.
- **Live kit feel**: velocity-layered `snare` (rimshot crack on `X`, soft wire ghost on `o`) and automatic hi-hat choke
  groups (`hat` cleanly chokes ringing `hat_open`).

**Composition & long-form music**
- **Per-section key modulations**: `s.key_change('Finale', 'B minor')` / `s.modulate('Finale', +2)` + `transpose_chords()`
  and `vary(..., semitones=+2)`. `harmony=()`, trills, bass approach tones and `critique()` all follow the active key.
- **Per-section meter changes**: `s.meter('Bridge', '7/8')` or inline `s.form('Charge:16 Bridge:8@7/8 Finale:16')`.
- **Expressive articulations**: `^` marcato/sfz, `/` upward scoop/rip, `\` downward fall, `v` vibrato bloom.
- **Continuous section automation**: `s.automate('Omen', 'harmony', high_cut=(650, 15000))` for filter sweeps, level
  swells and stereo width ramps.
- **Long-form raid/flagship forms**: updated guidance and `raid` profile for 2:30–4:00 multi-movement themes.

**Mixing, speed & workflow**
- **Multi-room bus routing**: `s.space('drums', 'room', size=0.7)` while the orchestra sits in a wider hall.
- **Band-limited sidechain (dynamic EQ)**: `s.duck('harmony', by='melody', band=(900, 3500), depth=2.5)`.
- **Bus compression & transient punch**: `s.compress('drums', amount=1.1, punch=0.4)`.
- **Minimum-phase low-cuts & IR/wavetable caching**: eliminates transient pre-ringing and speeds up orchestral renders.
- **Fast draft mode**: `s.master('raid', draft=True)` for rapid auditioning of 3–4 minute pieces.
- **Structural reference blueprints**: `analyze_audio.py ref.mp3 --blueprint` extracts pacing, loudness arc, attack
  density, brightness and stereo width (zero melody copying).

## 2.0 (2026-12-23)

A new engine, `maestro2`. 1.0 is kept unchanged as its own copy (`maestro-v1`).

**Writing music**
- `Score`: form, chord symbols, voice-led pads, bass and arpeggio figures, drum patterns, and a small melody language
  that checks every bar.
- `critique()` finds notes outside an instrument's range, held clashes, mud, copied sections, tunes that never breathe and
  loops that do not lead home, before anything is rendered.
- `vary()` develops a theme (sequence, inversion, other mode, half speed). MIDI export.
- Intro-then-loop, layered stems, one-shots with a natural ending, tempo changes, swing, odd meters.

**Sound**
- 81 instruments instead of 13. Melody voices play phrases with slurs and breaths. Soft is darker, and repeated notes differ.
- 28 families of sound effects and 17 ambience beds.
- Named rooms, tempo-locked echo, per-bus tone, drive, width and ducking.

## 1.0

Thirteen instruments, circular stereo mixer with convolution reverb, mastering to RMS, WAV/OGG export, analyzer, and guides
for instruments and composition.

# Writing a Score (Maestro 3.0)

Everything is counted in **beats** (quarter notes) and **dB beside a sensible default**, so `level=0` is a good
start for every part.

## Setting up

```python
s = Score('Title', bpm=96, meter=4, key='D dorian', seed=1, swing=0.0)
s.form('intro:4 A:8 B:8 Bridge:4@3/4 Finale:8')          # inline @meter per section supported
s.loop_from('A')                                         # optional: what comes before is heard once
s.modulate('Finale', +2)                                 # or s.key_change('Finale', 'E dorian')
s.tempo('Finale', 96, to=108)                            # another tempo, or a gradual change
s.dynamics(intro=-4, A=-2, B=(-2, 1), Bridge=-1, Finale=(1, 2))
```

- `meter`: beats per bar, or `'6/8'` (3 beats), `'12/8'` (6), `'7/8'` (3.5). Override specific sections with
  `s.meter('Bridge', '7/8')` or inline `@7/8` in `s.form(...)`.
- Keys & modulations: `s.key_change('Finale', 'B minor')` or `s.modulate('Finale', +2)` updates `harmony=()`, trills,
  bass approach notes (`a`) and `critique()` automatically for those sections. Use `transpose_chords(bars, +2)` and
  `vary(tune, semitones=+2)` to shift progressions and themes cleanly.
- **Where**: `'A'` = every section called A; `'A.2'` = the second one only; `'A C'` = both; `'*'` = all; `'* -intro'` = all but intro.

## Harmony

```python
s.chords('A', 'Dm9 | Bbmaj7 C | F/A:3 E7b9:1 | % | Gm9 | Asus4 A | Dm | A7')
```

Bars are split by `|`. Chords share a bar equally unless given beats; `%` repeats the last bar. Symbols: `m maj7 7 9 11
13 6 6/9 sus2 sus4 add9 dim dim7 m7b5 aug 5 b9 #11 no3`, any slash bass.

## Parts

| Call | Plays |
|---|---|
| `line(where, voice, text, octave=0, harmony=())` | a melody with continuous legato phrasing on solo & ensemble voices |
| `pad(where, voice, voices=4, register=('F3','F5'))` | held chords, voice-led |
| `comp(where, voice, rhythm, step=.5, voices=3, register=…, length=…)` | chords in a rhythm: `X` loud, `x` normal, `o` soft, `-` hold on, `.` rest |
| `arp(where, voice, pattern, step=.5, register='A3', tones=4)` | a figure of chord tones counted upwards: `'0 2 4+6 . 3! _'` |
| `bass(where, voice, pattern, register=('E1','E3'))` | `R` root, `3 5 7` chord tones, `8` octave, `a` step towards next root, `.` rest |
| `beat(where, {'kick': 'x...', …}, step=.25, fill={…}, fill_bars=1, levels={…})` | drums: `X x o`, `r` double stroke, `f` flam; closed `hat` auto-chokes `hat_open` |
| `hit(where, voice, at='3:1', note=None, beats=None)` | single sounds; `at` = bar, `'bar:beat'` or a list |
| `lead_in(where, voice, beats=4)` | a swell, riser or roll that lands on the section's first beat |

Options every part takes: `level` dB, `pan` -1..1, `send` room amount 0..1, `bus` name, `echo` 0..1, `human` (0 = machine,
1 = default), `ring` seconds a plucked note may outlast its length, `strum` seconds per string, `name`.
Any other keyword goes to the instrument: `bright=.6`, `pedal=.5`, `open_vowel=(.25, .95)`, `syllable='da'`, `mute=1`.

## Melody language

One token per note, bars split by `|`. Each bar is counted against its section's meter, and mistakes name the bar.

| Token | Meaning |
|---|---|
| `D5:1.5` | note : beats. The length is remembered: `D5:1 E5 F5` is three quarter notes |
| `F5:1/3` | fractions |
| `r:1` `~:2` | rest; hold the previous note on |
| `D4+F4+A4:2` | several notes together |
| `%` | the previous bar again |
| `pp p mp mf f ff` | loudness from here on |
| `<` `>` | grow or fade until the next marking |
| `!` `'` `,` `t` | accent, short/staccato, breathe after, trill (`A5:2t,`) |
| `^` `/` `\` `v` | **Maestro 3.0**: marcato/sfz, upward scoop/rip (`/A5:1` or `A5:1/`), downward fall (`E5:2\`), vibrato bloom (`A5:2v`) |

Notes that touch are slurred by both solo voices AND orchestral sections (`strings`, `strings_high`, `horns`, `trumpets`,
`low_brass`, `war_horns`, `choir`); a comma or rest lets the players breathe.

## Developing a theme

```python
theme = 'E5:1.5 D5:.5 B4:2 | C5:1 D5 E5:2'
vary(theme, 'E minor', steps=-2)            # sequence, two scale steps lower
vary(theme, 'E minor', flip=True)           # upside down
vary(theme, 'E minor', stretch=2)           # half speed: now four bars
vary(theme, 'E minor', to='E major')        # same tune in another light
vary(theme, semitones=+2)                   # exact chromatic modulation up a whole step
```

## Desk, rooms, dynamic EQ & automation

Parts play into buses: `melody harmony motion bass drums fx` (or custom `bus=`).

```python
s.echo(.75, feedback=.4)                                        # tempo-locked echo
s.space('drums', 'room', size=.75)                              # per-bus room (tight kit while orchestra uses hall)
s.compress('drums', amount=1.1, punch=.4)                       # bus glue + crisp transient punch
s.duck('harmony', by='melody', band=(900, 3500), depth=2.5)     # dynamic EQ: carve only the melody's presence pocket
s.duck('bass', by='drums', band=(20, 160), depth=3.0)           # carve only sub/low-bass under kick hits
s.automate('A', 'harmony', high_cut=(700, 15000))               # continuous filter/level/width sweep across sections
s.tone('motion', low_cut=180, air=-1.5)                         # minimum-phase low_cut + bells + air shelf
s.drive('bass', 1.4); s.width('harmony', 1.15); s.level('drums', -1)
```

## Rendering

```python
m = s.master('raid', space='hall', draft=True)          # ~3x faster sketch for auditioning long tracks
m = s.master('raid', space='hall', size=1.05)           # full 44.1 kHz studio master
m = s.master('battle', only='B')                        # one section, for a quick try
m = s.master('battle', solo=['bass', 'drums'])          # parts or buses
m = s.master('victory', loop=False, tail=4)             # one-shot that rings out
print(m)                                                # seconds, LUFS, range, true peak, limiter, glue
m.save('out/title', ogg=True, stems=True)               # title.wav, .ogg, .json, title_stems/
s.to_midi('out/title.mid')
```

## Below the Score

```python
mix = Mix(40, space='cave', loop=True)
for k, note in enumerate(('D3', 'A3', 'E4', 'A4')):
    mix.add(glass(note, 9.0, attack=3.0), at=k * 10, gain=.2, pan=(-.5, .5, -.2, .3)[k], send=.7)
mix.master(profile='ambient').save('out/cavern')
```

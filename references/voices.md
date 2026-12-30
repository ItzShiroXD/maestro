# Voices

<!-- written by tests/docs.py from the code; change the docstrings instead -->

All 87 voices in Maestro 3.0 are levelled against each other: at `level=0` and `vel=.8` they arrive equally strong in
their role. Ranges are where the instrument is believable; `critique()` reports notes outside. Every pitched voice takes
`vel` 0-1 (softer is also darker) and `variant` (another take of the same note; `Score` rotates takes automatically).

Voices marked with **legato** perform whole phrases continuously with slurs, pitch-tracked wavetables, breaths, marcato
(`^`), scoops/rips (`/`), falls (`\`) and vibrato blooms (`v`) — including both solo instruments (`violin`, `cello`,
`flute`, `oboe`, `clarinet`, `horn`, `trumpet`, `singer`, `lead`, `lead_guitar`) and full orchestral sections (`strings`,
`strings_high`, `horns`, `trumpets`, `low_brass`, `war_horns`, `choir`).

`power_guitar` adds its own fifth: give it single notes with `.bass(...)`, never chords with `.pad(...)`.

## Strings

| Voice | Range | Character | Settings |
|---|---|---|---|
| `strings` | C1-E7 | A bowed section with legato phrasing: pads, swells, sung melodies in unison. *(legato)* | `bright=0.5, attack=0.35, release=0.9, players=7, vibrato=1.0, width=0.85` |
| `strings_high` | C4-E7 | Gleaming high violin section with legato phrasing: soaring JRPG/boss melodies without low-mid mud. *(legato)* | `bright=0.68, attack=0.08, release=0.35, players=7, vibrato=1.1, width=0.85` |
| `tremolo` | C1-E7 | Shivering repeated bows: suspense, cold, danger just out of sight. | `bright=0.45, attack=0.15, release=0.25, rate=11.0, players=7, width=0.95` |
| `spicc` | C1-E7 | Short off-the-string strokes: gallops, ostinatos, urgency. `dur` 0.08-0.25 s. | `accent=1.0, bright=0.55, players=5, width=0.55` |
| `pizz` | C1-C7 | Plucked section: mischief, tiptoe, light towns. | `players=4` |
| `violin` | G3-A7 | Solo violin with pitch-tracked phrasing. Sweet above A4, throaty below. *(legato)* |  |
| `viola` | C3-E6 | Solo viola: dusky, human, good for loneliness. *(legato)* |  |
| `cello` | C2-A5 | Solo cello: grief, dignity, memory. *(legato)* |  |

## Winds and brass

| Voice | Range | Character | Settings |
|---|---|---|---|
| `flute` | C4-C7 | Concert flute: air, distance, daybreak. *(legato)* |  |
| `panflute` | G3-G6 | Breathy pipe: wind-worn places, old customs. *(legato)* |  |
| `ocarina` | A4-F6 | Round clay whistle: childhood, small towns. *(legato)* |  |
| `whistle` | D5-D7 | Tin whistle or recorder: fields, travel, folk dances. *(legato)* |  |
| `clarinet` | D3-G6 | Hollow and warm: evening, wit, thought. *(legato)* |  |
| `oboe` | Bb3-G6 | Plaintive reed: longing, pastoral sadness. *(legato)* |  |
| `bassoon` | Bb1-D5 | Low reed: creatures, comedy, damp corridors. *(legato)* |  |
| `horn` | F2-F5 | French horn: nobility, distance, a call across a valley. *(legato)* | `bright=0.6` |
| `trumpet` | E3-C6 | Trumpet: heraldry, triumph, alarm. *(legato)* | `bright=0.6` |
| `horns` | F2-F5 | Four French horns with legato phrasing: heroic themes, wide chords, rips and falls. *(legato)* | `bright=0.65, attack=0.06, release=0.25, players=4, width=0.6` |
| `trumpets` | E3-C6 | Three trumpets with legato phrasing: fanfares, stabs, heroic themes. *(legato)* | `bright=0.6, attack=0.03, release=0.16, players=3, width=0.5` |
| `low_brass` | E1-Bb4 | Trombones and tuba with legato phrasing: threat, weight, stabs under a boss. *(legato)* | `bright=0.6, attack=0.045, release=0.22, players=4, width=0.5` |
| `brass_stab` | C2-C6 | Crisp orchestral tutti brass punch (horns + trumpets + trombones): boss accents and fanfares. | `bright=0.82, players=5, width=0.7` |
| `war_horns` | E1-E4 | Monumental unison war horns with gravelly brass flare: raid openings, dragon calls, siege marches. *(legato)* | `bright=0.68, attack=0.08, release=0.35, players=6, width=0.8` |

## Voices and organ

| Voice | Range | Character | Settings |
|---|---|---|---|
| `choir` | E2-C6 | Multi-formant stereo choir with legato phrasing, vowel morphing `open_vowel=(.2,.95)` and optional `syllable`. *(legato)* | `open_vowel=0.5, syllable='', attack=0.6, release=1.0, players=9, width=0.9` |
| `singer` | A2-C6 | One wordless voice (soprano high, tenor low): lament, spirits, the human centre of a scene. *(legato)* |  |
| `organ` | C1-C6 | Pipe organ. `stops` = levels of the 8', 4', 2 2/3', 2' and mixture ranks; `reed` adds snarl. | `stops=(1.0, 0.7, 0.45, 0.3, 0.22), attack=0.04, release=0.28, reed=0.25, tremulant=0.0` |

## Keys and plucked

| Voice | Range | Character | Settings |
|---|---|---|---|
| `piano` | A0-C8 | Concert grand piano with sympathetic `pedal` resonance & undamped high strings. `felt` 1 = soft upright. | `bright=0.55, felt=0.0, pedal=0.45` |
| `harp` | C1-G7 | Concert harp: water, dream, light, a page turning. |  |
| `guitar` | E2-B5 | Acoustic guitar, nylon (0) to steel (1): campfires, roads, safe rooms. | `steel=0.0` |
| `harpsichord` | F1-F6 | Two ranks of quills: courts, clockwork, aristocratic menace. |  |
| `koto` | D2-D7 | Bright zither or lute with a firm pick: deserts, gardens, old stories. |  |
| `bass_pluck` | E1-G3 | Upright bass, plucked: grounds towns, jazz, sneaking. |  |
| `electric_bass` | B0-G3 | Electric bass guitar (fingered 0 to picked 1): punchy JRPG/rock low end with crisp string bite. | `pick=0.55, drive=1.5` |
| `epiano` | E1-E7 | Tine electric piano: late night, rain on glass, lo-fi rest. | `tremolo=0.25` |

## Bells, bars and glass

| Voice | Range | Character | Settings |
|---|---|---|---|
| `celesta` | C4-C8 | Snow, crystals, wonder, a secret found. |  |
| `glockenspiel` | G4-C8 | Harder and brighter than the celesta: magic, reward, frost edges. |  |
| `music_box` | C4-C7 | Innocence, memory, and both of them gone wrong. |  |
| `kalimba` | B3-E6 | Thumb piano: warm, small, playful, rainy afternoons. |  |
| `marimba` | C2-C7 | Wooden bars: jungle, puzzle, light movement. |  |
| `vibraphone` | F3-F6 | Metal bars with a slow motor: night, lounge, underwater calm. | `motor=4.6` |
| `handpan` | C3-A5 | Steel tongue or handpan: meditation, dusk, floating. |  |
| `chimes` | C3-C6 | Tubular bells: hours, omens, ceremony. |  |
| `bell` | G1-C5 | A cast church bell with its minor third: cathedrals, death, warning. |  |
| `glass` | C3-C6 | Rubbed glass: ghosts, ice, held breath. | `attack=0.35, release=0.9` |

## Synths and electric

| Voice | Range | Character | Settings |
|---|---|---|---|
| `pad` | C1-C7 | Warm analogue pad whose colour drifts by itself: space, calm, night, menus. | `bright=0.35, attack=0.9, release=1.4, motion=0.35, players=7, width=1.0` |
| `glass_pad` | C2-C7 | Cold, clear, almost sine: ice, stars, menus, memory. | `attack=1.1, release=1.8, shimmer=0.3, width=1.0` |
| `pluck_synth` | A1-C7 | Filtered synth pluck for arpeggios: machines, neon, code. | `bright=0.5, width=0.6` |
| `synth_arp` | C2-C7 | Crystalline JRPG hybrid FM/analog arpeggio: glassy bell transient into a clean shimmering body. | `bright=0.65, width=0.7` |
| `synth_bass` | C1-C4 | Growling mono bass with closing filter & asymmetric tube warmth: pursuit, industry, bosses. | `bright=0.45, drive=1.6, release=0.07, bite=1.0` |
| `sub` | C1-C3 | Almost pure low sine with enough second harmonic to survive small speakers. | `attack=0.02, release=0.12` |
| `lead` | C3-C7 | Singing synth lead: neon, machines, final forms. *(legato)* |  |
| `lead_guitar` | E3-E6 | Tube-driven solo guitar with pitch bends, pick bite & 4x12 cab: defiance over a boss theme. *(legato)* |  |
| `power_guitar` | B0-E4 | Double-tracked tube rhythm guitars. `mute` 1 = tight chunky palm-mute chug, 0 = wide open chord. | `mute=0.0, drive=13.0, fifth=True` |
| `chip` | C2-C8 | Console pulse wave without the aliasing: retro games on purpose. `duty` 0.5, 0.25 or 0.125. | `duty=0.25, release=0.02, vibrato=0.0, decay=0.0` |
| `chip_tri` | C1-C6 | Console triangle wave: retro bass and soft leads. | `release=0.015` |

## Drums and percussion

| Voice | Range | Character | Settings |
|---|---|---|---|
| `kick` |  | `style`: 'soft' (felt, chill), 'rock', 'metal' (clicky, fast), 'electro' (long, deep), 'orch' (concert). | `style='rock'` |
| `snare` |  | Snare drum with velocity layers: `X` (>=.92) adds rimshot crack; `o` (<=.55) plays soft ghost wires. | `snares=0.6, tone=190.0` |
| `brush` |  | Wire brush on a snare: lounge, rain, small hours. |  |
| `clap` |  | Several hands at once. |  |
| `snap` |  | Finger snap. |  |
| `rim` |  | Stick across the rim: dry clicks, tension, waltz backbeats. |  |
| `hat` |  | Hi-hat, closed (0) to open (1). Closed hits automatically choke ringing open hats in Score. | `open=0.0` |
| `ride` |  | Ride cymbal; `bell` adds the clear ping of the cup. | `bell=0.25` |
| `cymbal` |  | Crash. The low wash outlives the bright splash, as real bronze does. |  |
| `tom` |  | Kit tom at any pitch (80 floor .. 180 high). |  |
| `drum` |  | Orchestral drum at any pitch: 45-60 Hz war drum, 70-110 tom, 120+ field drum. `tone` = length of ring. | `tone=0.5` |
| `taiko` |  | Huge barrel drum: armies, giants, raid bosses. |  |
| `timpani` |  | Kettledrum, tuned: pass a note between D2 and A3. `roll` = seconds of roll with a crescendo. | `roll=0.0` |
| `frame_drum` |  | Hand-held skin drum. `stroke`: 'dum' (centre) or 'tek' (edge). Old roads, ritual, travel. | `stroke='dum'` |
| `hand_drum` |  | Conga or goblet drum. `stroke`: 'bass', 'tone' or 'slap'. Jungle, desert, markets. | `stroke='tone'` |
| `shaker` |  | Seeds in a gourd: gentle movement without weight. |  |
| `tambourine` |  | Jingles: dances, festivals, forward motion. |  |
| `sleigh_bells` |  | A shake of small bells: snow, sleds, winter markets. |  |
| `triangle` |  | Triangle, ringing or `muted`. | `muted=False` |
| `woodblock` |  | Hollow wood: clocks, puzzles, comedy. |  |
| `claves` |  | Two hard sticks: sharp and high. |  |
| `anvil` |  | Struck iron: forges, prisons, war machines. |  |
| `gong` |  | Tam-tam. The shimmer blooms after the strike. Rituals, reveals, defeat. |  |

## Effects inside music

| Voice | Range | Character | Settings |
|---|---|---|---|
| `cymbal_swell` |  | Soft mallets growing into the next bar. The peak falls exactly at `dur`; a tail follows it. |  |
| `reverse_cymbal` |  | A crash backwards: sucked into the downbeat that comes at `dur`. |  |
| `riser` |  | Noise and pitch climbing together: a door is about to open. | `low=300.0, high=7000.0, tone=0.4` |
| `sub_drop` |  | A sine falling through the floor, under a big hit. |  |
| `boom` |  | Cinematic impact: drum, sub and falling debris in one. |  |
| `cinematic_drop` |  | Colossal boss-phase impact: sub-bass dive + war drum punch + shimmering bronze wash. |  |
| `braam` |  | A wall of low brass that opens and closes: dread at the scale of buildings. | `bright=0.7` |
| `heartbeat` |  | Lub-dub. Stealth, low health, dread. |  |
| `waterphone` |  | Bowed metal rods over water: something wrong in an empty place. |  |
| `cluster` |  | High strings a semitone apart, optionally sliding up by `rise` semitones: horror and vertigo. | `rise=0.0, notes=6, bright=0.55` |

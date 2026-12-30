# Moods

Starting points, not recipes to fill in. Take the row, then change one thing on purpose (an odd meter, an unexpected
solo instrument, a chord from outside the key) so the place has its own face. Chords are examples in one key;
write your own. BPM is what a foot would tap; in 6/8 and 12/8 the Score counts quarter notes, so give it 1.5 times that number.

## Rest and wonder (`calm`, `ambient`)

| Situation | BPM, meter | Mode and harmony | Palette | Movement |
|---|---|---|---|---|
| Snowfield, frost | 60-76, 4 or 3 | major with add9/maj7, or dorian: `Dadd9 F#m7 Gmaj9` | felt piano, celesta, glass_pad, flute, solo violin | piano or harp eighths; sleigh_bells barely there |
| Night, stars, menu | 54-72 | lydian: `Cmaj7 D/C Bm7 Em9` | glass_pad, epiano, vibraphone, choir at `open_vowel=.1` | long tones, single notes with echo |
| Rest point, campfire | 66-84, 3 or 4 | major, plagal: `G Cadd9 G/B Am7` | guitar, clarinet, bass_pluck, kalimba | fingerpicked arp; no kit |
| Memory, loss | 58-70 | minor with a borrowed major IV or a late major chord | felt piano, cello, singer, music_box | tune alone first; harmony arrives later |
| Underwater | 56-70, 6/8 | mixolydian or whole-tone passing chords | vibraphone, handpan, pad with `motion=.6`, harp | slow waves in dynamics; `high_cut` on harmony |
| Cathedral, sacred | 50-66 | modal, open fifths, pedal bass | organ with few stops, choir, chimes, bell | chords change every two bars |

Calm music fails in two ways: nothing happens, or everything glitters. Give it one hummable line, one moving part, one
held colour. Keep the bell instruments sparse and soft above C6.

## Places and roads (`explore`, `town`)

| Situation | BPM, meter | Mode and harmony | Palette | Movement |
|---|---|---|---|---|
| Open fields, travel | 96-116 | mixolydian or major: `D C/D G D/F#` | whistle, horn, guitar with `steel=.6`, strings, frame_drum | dotted rhythm; a tune with leaps of a fourth or fifth |
| Forest, ruins | 76-92, 6/8 or 5 | dorian: `Em7 A Em7 D` | ocarina or oboe, harp, viola, marimba | arp that is longer than a bar |
| Village, shop | 92-120, or 3 at 140 | major with secondary dominants: `F D7 Gm C7` | pizz, clarinet, bassoon, bass_pluck, brush, snap | walking bass; swing .3-.6 |
| Desert, market | 88-108 | phrygian dominant or double harmonic | koto, violin, `dum`/`tek`, hand_drum, tambourine | tune circles a few notes; ornaments with `t` |
| Cave, dungeon | 66-88 | minor or phrygian over a pedal | low clarinet, marimba, glass, heartbeat or low drum | short motif, echo, long gaps |
| Machine, factory | 100-126 | minor, two chords | synth_bass, pluck_synth, anvil, woodblock | interlocking 16ths, sudden dropouts |
| Retro, arcade | 130-165 | major or minor, quick changes | chip (duty .5 and .25), chip_tri, kick `electro`, hat | fast arps instead of chords; `space='dry'` |
| Neon city | 84-110 | minor 9 chords: `Cm9 Abmaj7 Fm9 G7#5` | pad, synth_bass, lead, clap, epiano | off-beat bass, `duck` harmony by drums |

## Tension (`tension`)

| Situation | BPM, meter | What does the work | Palette |
|---|---|---|---|
| Stealth, being hunted | 80-100 | a pulse and no tune; `bII` over the tonic pedal; phrases that stop short | heartbeat, pizz, rim, spicc at `bright=.4`, waterphone |
| Horror, wrongness | free, 50-60 | no meter you can count; semitone clusters; a child's instrument out of place | cluster, glass, music_box, bell, sub, silence |
| Countdown, escape | 132-160 | ostinato that gains a layer every eight bars; rising bass | spicc, taiko, low_brass, riser |
| Before the boss door | 50-70 | drone, distant drum, one chord that never resolves | choir `open_vowel=0`, taiko soft, gong, low strings |
| Mystery, investigation | 84-104, 3 or 5 | minor with major 7th; chromatic inner line | vibraphone, bassoon, pizz, harp above C6 |

Tension comes from what is withheld. Keep it dark (few sounds above 4 kHz), leave holes, and make one sound unlike
everything else in the piece. Prepare it as stems: see adaptive.md.

## Fighting (`battle`, `boss`)

| Situation | BPM, meter | Mode and harmony | Palette | Movement |
|---|---|---|---|---|
| Ordinary battle | 140-165 | minor with bVI, bVII: `Em C D Em` | spicc, horns, violin, trumpets, low_brass, rock kick, snare | 3+3+2 bass, theme in long notes above |
| Chase | 160-184 | minor, one chord per two bars | spicc, synth_bass or low strings, snare, taiko | constant 16ths; bar lines hidden |
| Noble duel | 138-156 in 3, or 12/8 at 132 | harmonic minor, circle of fifths | harpsichord, violin, cello, timpani, snare `snares=.3` | waltz accents; two tunes in dialogue |
| Beast, giant | 90-120, 4 or 7 | phrygian, low pedal | low_brass, taiko, tom, braam, choir, anvil | heavy down-beats and gaps; odd bar lengths |
| Holy or fallen being | 100-150 | minor to parallel major and back | organ, choir, singer, bell, horns | hymn over drums; chords in half notes |
| Metal, defiance | 150-190 | minor, `R R bII` riffs | power_guitar `mute=1` through `.bass`, lead_guitar, kick `metal` | gallop; half-time break |
| Final phase | previous + 10-25% | the first theme transformed: `vary(... to=)`, higher key, or in major | everything already heard, plus one new voice | shorter intro, fewer pauses, one collapse to near silence |

A boss theme needs, in some order: an unhurried warning/build-up (8-16 bars), a groove, the main theme, a luminous
contrasting lift, a **breakdown** where the kit stops, an extended solo/duet or meter-shifted bridge, and a final
statement — often modulated up a whole step (`s.modulate('Finale', +2)`) — that towers above everything before. Aim
for **110-150 seconds** for standard bosses and **150-225 seconds (2:30-3:45)** for flagship raid bosses and final
encounters (at 165+ BPM, 8 bars is only ~11 seconds, so give major movements 12-16 bars). Ordinary battle music must
survive two hundred hearings: shorter theme, less choir, fewer climaxes.

## Endings and moments

| Situation | Shape |
|---|---|
| Victory loop (`victory`) | 110-132, major; four-bar fanfare, then something easy to stand in while counting rewards |
| Boss defeated | one-shot, 4-8 s: a held chord that turns major, bell, swell away; `loop=False, tail=4` |
| Game over | one-shot, 3-6 s: falling line, unresolved or soft minor; never a joke unless the game is one |
| Title screen | the main theme, slow and bare, 60-90 s; the first five seconds matter most |
| Story scene | follow the dialogue: sparse, no strong beat, 40-60 s loop, mid-range left free |
| Credits | the themes in the order the player met them; may be `loop=False` and long |

## Families

Tracks for one game should be relatives. Pick two or three things to share: a motif of three to five notes, a solo
instrument for a character, one mode, one room. State the motif clearly in the title theme and hide it everywhere else.

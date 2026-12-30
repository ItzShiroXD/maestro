# Composing

## A tune people remember

1. **Rhythm first.** Clap it. If the rhythm alone is recognisable, almost any notes will work. Mix one long note, one
   dotted or syncopated figure and one short run.
2. **Two bars are the seed.** Say it, repeat it with a small change, take it somewhere else, bring it home:
   *idea, idea', contrast, cadence*. That is eight bars.
3. **Mostly steps, one leap.** A leap (a fourth, fifth or sixth) is the emotional moment; step back the other way after it.
4. **One summit.** The highest note comes once, about two thirds of the way through a section.
5. **Lean on the chord, then off it.** Long notes on strong beats are chord tones, or 9ths and 4ths that resolve by step.
   The critique flags held notes that clash.
6. **End phrases differently.** Bar 4 ends open (2nd or 5th of the key), bar 8 closes, except the last bar of the loop, which
   stays open so the repeat is wanted.
7. **Leave room.** At least a beat of silence in every four bars. Another part may answer there.

## Harmony that moves

| Feeling | Do |
|---|---|
| Warm, still | add9, maj7, 6; two bars per chord; common tones on top |
| Bright distance | bVII and IV over a tonic pedal (mixolydian), or a major II (lydian) |
| Bittersweet | minor iv in a major key; major IV in a minor key (dorian) |
| Nobility under threat | i bVI bIII bVII, with the bass walking between them |
| Dread | bII over the tonic pedal; tritone apart chords; no third |
| Lift | up a minor third or a whole step for the last section; or relative major |
| Drive | one chord, moving bass; change on the "and" of 4 |

- Change the *rate* of harmony between sections: one chord per bar in A, two bars in B, two per bar before the climax.
- Slash chords make a singable bass line: `Dm Dm/C Bb F/A Gm`.
- Last bar: V7, V7sus4, bVII, bII or iv. Never the tonic if bar 1 begins on it.

## Form

| Length | Shape |
|---|---|
| Calm, 32-48 bars | A (bare) B (warmer) A2 (fullest, tune in a new voice) C (thins out, turns home) |
| Exploration, 48-72 | intro A A2 B A3 C, with a counter-melody only from A2 on (100-160 s) |
| Battle, 48-64 | A B A2 C (lets go) D (lifts) |
| Standard Boss, 64-88 | intro (once) A B A2 break C D, `loop_from('A')` (100-140 s) |
| Flagship Raid Boss, 112-160 | Omen:12-16 (slow build) -> A:16 -> B:16 -> A2:16 -> Bridge/Duet:16 -> Breakdown:12-16 -> Build:8 -> Modulated Climax (+2 semitones):16-32, `loop_from('A')` (2:30-3:45) |
| Tension stems | three equal sections; each stem has its own arc |

Write down what enters and what leaves at every section. If two sections have the same parts, the same octave and the
same loudness, they are one section played twice; the critique will say so.

## Energy without volume

In rough order of effect: rhythm subdivides (8ths to 16ths), bass moves more, register opens upwards, harmony quickens,
layers join, tone brightens, level rises. Use the first ones first. To calm down, reverse it.

## Orchestration by octave

| Range | One of |
|---|---|
| C1-C2 | bass or sub, or kick/taiko on the beat. Not two sustained parts |
| C2-C3 | bass line, cello, low_brass in open fifths or octaves |
| C3-C4 | harmony, left hand, power_guitar |
| C4-C5 | horns, viola, clarinet, choir, comping: the busiest area, so choose |
| C5-C6 | melody: violin, flute, trumpet, singer |
| C6-C7 | sparkle: celesta, glockenspiel, high strings. Seldom, softly |

- Double a tune at the octave for power, in thirds or sixths for warmth, in unison with a different attack (violin plus
  celesta) for clarity.
- Give the counter-line the opposite rhythm: it moves when the tune holds.
- Pan by job: bass, kick, snare and lead near the centre, movers out to the sides, pads wide. Voices of sections are
  already stereo.

## When it is not working

| What you notice | Usually |
|---|---|
| Wanders | no repeated motif; write the seed again and reuse it three times |
| Sounds like an exercise | every note the same length; no rests; tune starts on every down-beat. Try an upbeat |
| Flat | all sections equally full. Halve one, and drop the drums somewhere |
| Cluttered | two active parts in one octave; mute parts with `solo=` until the tune is clear |
| Tense piece is just noisy | too many notes. Remove the tune, keep the pulse, leave gaps |
| Calm piece is sleepy | harmony never leaves home; add one unexpected chord and one rising phrase |
| Boss theme tires | constant 16ths and cymbals. Put them in half of the sections |
| The loop jars | last chord does not lead to the first, or a new section starts with a crash every time round |
| Machine-like | `human=0`, one dynamic for a whole line, exact repeats: add `<` and `>`, accents, a changed ending |

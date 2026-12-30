# Music that follows the game

Find out first what the game's audio code can do. Many games can only play and cross-fade one track; write for that.

## Layers (stems)

One piece, exported as files of identical length that start together; the game only changes their volumes.

```python
s.beat('*', {'heartbeat': 'x.......'}, step=.5, bus='alert')
s.pad('*', tremolo, bus='danger')
s.master('tension').save('out/hunt', ogg=True, stems=True)      # hunt_stems/hunt_alert.wav, hunt_danger.wav ...
```

- A stem is a bus. Name buses after game states, not instruments.
- Every combination must work. The lowest layer carries the harmony; upper layers never contradict it.
- All stems together give the finished mix, already mastered: at full volume they add up to exactly that file. A quiet
  layer alone is quiet on purpose.
- Fade in over 0.5-2 beats, out over 1-2 bars. Start all stems at once and keep silent ones playing.
- `examples/tension_layers.py` is a complete case.

## Intro, then loop

`s.loop_from('A')` keeps the intro in the file and marks where the loop begins, and the loop's first bar already carries
the tail of the last. The loop points are written into the WAV, into the OGG as `LOOPSTART`/`LOOPLENGTH` tags, and into the JSON.

| Engine | Whole-file loop | Loop that starts later |
|---|---|---|
| Godot | OGG import: Loop on; or `stream.loop = true` | `stream.loop_offset = loop_start_seconds` from the JSON; WAV import can detect the points |
| Unity | AudioSource Loop on, OGG or WAV | two clips: intro with `PlayScheduled`, then the loop at intro length |
| Unreal | Sound Wave: Looping | intro and loop as two waves in a MetaSound or Cue |
| GameMaker | `audio_play_sound(..., true)` | `audio_sound_loop_start()` / `audio_sound_loop_end()` in seconds |
| RPG Maker MV/MZ | OGG tags are read | OGG tags are read |
| Web Audio | decode, `source.loop = true` | `loopStart`, `loopEnd` in seconds |
| FMOD, Wwise | loop region on the event | draw the region from the JSON values |

Engines change; try it in the project. For two files: `write_wav('intro.wav', m.audio[:, :m.loop_start])` and
`write_wav('loop.wav', m.audio[:, m.loop_start:])`. Never ship a loop as MP3: the format adds silence.

## Boss phases

- Same key or a related one, faster by 8-25%, and **the same theme**, transformed. The player should feel it is the same
  enemy with the mask off.
- Change on a moment the game already has: a roar, a stagger, a line. Fade the old track in 0.3-1 s, let one beat to two
  seconds of near silence do the work, then start phase two on its first beat. A `riser` or `boom` can cover the gap.
- Phase two begins at full energy; it has no long intro.

## Stings

Short one-shots played over or instead of the music: found a secret, item, level up, victory, defeat.

```python
t = Score('Secret Found', bpm=120, key='D major')
t.form('A:2')
t.chords('A', 'D | A7sus4 D:2')
t.line('A', celesta, 'mf D5:.5 F#5 A5 D6:.5 E6:1 C#6:1 | D6:4')
t.pad('A', strings, voices=3, attack=.1, level=-2)
t.master('victory', loop=False, tail=3).save('out/secret', ogg=True)
```

Write them in the key of the music they interrupt, or duck the music 6-10 dB. Under three seconds if play continues.
`sfx.jingle(kind, root='D5')` has ready ones.

## Matching a room's music to its neighbours

- Neighbouring areas: keys a fourth, a fifth or a relative apart; tempos either equal or clearly different.
- An "indoor" or "night" version is the same score with fewer parts and another profile and room: keep the arrangement in a
  function that takes a flag.
- If the game cross-fades between two versions of one piece at the same position, tempo and form must be identical.

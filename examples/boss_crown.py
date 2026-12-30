"""A boss in three stages: a processional intro heard once, then a loop of theme, chase, collapse and blaze.

What makes it a boss: weight (organ, low brass, metal kit), one hook that every section bends into something else,
a half-time breakdown where the room goes quiet, and a last section that doubles the harmonic speed.
"""
from common import finish
from maestro2 import *

s = Score('The Crown That Eats Its King', bpm=166, meter=4, key='D harmonic minor', seed=21)
s.form('intro:4 A:8 B:8 A2:8 break:8 C:8 D:8')
s.loop_from('A')
s.chords('intro', 'Dm | Bb/D | Gm/D | A7b9')
s.chords('A A2', 'Dm | Dm | Bb | A7 | Gm | Dm/F | Edim | A7')
s.chords('B', 'Bb | C | Am | Dm | Gm | C/E | F | A7b9')
s.chords('break', 'Dm | % | Bbmaj7 | % | Gm9 | % | A7sus4 | A7b9')
s.chords('C', 'Dm:2 F:2 | Bb:2 C:2 | Gm:2 C:2 | A7 | Gm:2 Bb:2 | Dm:2 F:2 | Gm:2 Edim:2 | A7')
s.chords('D', 'Bb:2 C:2 | Dm:2 F:2 | Gm:2 A7:2 | Dm:2 D7:2 | Gm:2 C:2 | F:2 Bb:2 | Edim:2 A7:2 | A7')

hook = '''f D5:.75 A4:.75 Bb4:.5 A4:1 F4:1 | D5:.75 E5:.75 F5:.5 E5:2, | D5:.75 Bb4:.75 F5:.5 E5:1 D5:1 | C#5:3, r:1 |
          G5:.75 D5:.75 Eb5:.5 D5:1 Bb4:1 | F5:.75 E5:.75 D5:.5 A4:2, | G4:1 Bb4 E5 D5 | C#5:2 E5:1 C#5:1'''

# intro: the doors
s.pad('intro', organ, voices=4, register=('D3', 'D5'), level=2)
s.line('intro', choir, 'mf D4:1.5 F4:.5 A4:2 | Bb4:3, r:1 | < G4:1 Bb4 D5:2 | f C#5:4', open_vowel=.9, attack=.12, level=2, name='choir_call')
s.hit('intro', bell, at=[1, 3], note='D3', level=0)
s.hit('intro', timpani, at=[1, 2, 3], note='D2', level=0)
s.lead_in('A', snare, beats=1, vel=.9, level=-4)
s.lead_in('A', cymbal_swell, beats=6, level=-2)

# engine room
s.arp('A A2 C', spicc, "0! 1 2 1 3 2 1 2", step=.25, register='D4', tones=3, level=0)
s.arp('B D', harpsichord, "0! 2 4 2 3 5 4 2", step=.25, register='D4', tones=3, level=0)
s.bass('A A2 C', synth_bass, "R!:.5 R:.25 R:.25 R:.5 R:.5 R!:.5 R:.25 R:.25 R:.5 a:.5", register=('D1', 'F2'), level=-1)
s.bass('B D', synth_bass, "R!:.5 8:.5", register=('D1', 'F2'), level=-1)
s.bass('intro break', organ, 'R:4', register=('D2', 'D3'), level=-3, name='pedal')
s.bass('A A2 C', power_guitar, "R!':.5 R':.25 R':.25 R':.5 R':.5 R!':.5 R':.25 R':.25 R':.5 R':.5", register=('D2', 'D3'), mute=.8, level=-5, name='chugs')
s.bass('B D', power_guitar, 'R:4', register=('A2', 'A3'), level=-6, bus='harmony', name='guitar_wall')
s.pad('B D', organ, voices=4, register=('D3', 'F5'), level=-2, name='organ_wall')
s.comp('A A2', low_brass, 'X..x............', step=.25, voices=3, register=('D2', 'D4'), level=1)
s.comp('C', low_brass, 'X..x..x.X..x..x.', step=.25, voices=3, register=('D2', 'D4'), level=1)

# voices
s.line('A', trumpets, hook, level=1, name='hook')
s.line('A2', horns, hook, octave=-1, harmony=(2,), level=1, name='hook_low')
s.line('A2', trumpets, hook, level=-3, name='hook_over')
s.line('A2', choir, 'f r:2 F5:.5 E5:.5 D5:1, | r:2 D5:.5 E5:.5 F5:1, | r:2 F5:.5 D5:.5 Bb4:1, | r:2 E5:.5 G5:.5 E5:1,',
       open_vowel=1.0, attack=.05, release=.4, level=-1, name='choir_answer')
s.line('B', lead_guitar, '''f F5:3 D5:1 | E5:1.5 D5:.5 C5:2, | C5:1 E5 A5:2 | F5:1 E5 D5:2, |
                            Bb5:1.5 A5:.5 G5:2 | E5:1 G5 C6:2, | A5:1.5 G5:.5 F5:1 C5 | < E5:1 C#5 E5 G5''', level=0, echo=.2)
s.line('break', singer, '''p A4:3 D5:1 | F5:2 E5:1 D5, | D5:3 F5:1 | A5:3, r:1 | mp Bb5:3 A5:1 | G5:2 F5:1 D5, | < E5:2 G5:2 | f C#5:3, r:1''', level=2)
s.pad('break', strings, voices=4, register=('D3', 'D5'), attack=.7, bright=.3, level=1, name='break_strings')
s.arp('break', music_box, '0 . 3 . 2 . 4 .', step=.5, register='D5', tones=4, level=-3)
last = hook.replace('G4:1 Bb4 E5 D5', 'G5:1 D5 E5 Bb4')
s.line('C', trumpets, last, level=0, name='hook_again')
s.line('C', strings, last, octave=1, attack=.03, release=.15, bright=.7, level=-2, name='hook_high')
s.line('C', choir, '''f D4:2 F4:1 A4 | F4:2 G4:2, | Bb4:1.5 A4:.5 G4:2 | A4:3, r:1 | Bb4:2 D4:1 F4 | A4:2 C5:2, | Bb4:1.5 A4:.5 G4:2 | A4:3, r:1''', open_vowel=1.0, attack=.08, level=0, name='choir_low')
s.line('D', violin, '''ff F5:1 D5 G5 E5 | A5:1 F5 C6:2, | Bb5:1 G5 A5 E5 | F5:1 A5 D6:2, |
                       D6:1 Bb5 C6 G5 | A5:1 C6 D6:2, | Bb5:1 G5 A5 G5 | E5:1 G5 C#6:2''', harmony=(-2,), level=1, name='blaze')
s.line('D', choir, '''f D5:1.5 Bb4:.5 C5:2 | D5:2 C5:2, | Bb4:1 D5 E5:2 | F5:2 F#5:2, | G5:1.5 D5:.5 E5:2 | F5:4, | E5:1 G5 E5:2 | C#5:4,''', open_vowel=1.0, attack=.08, level=-1, name='choir_blaze')

# drums
metal, tight = {'style': 'metal'}, {'snares': .8}
fill = {'snare': ('xxxxX.xxX.xxXXXX', tight), 'tom_high': '....xx..........', 'tom_low': '..........xx....', 'kick': ('x.x.x.x.x.x.x.x.', metal)}
s.beat('A A2', {'kick': ('x.xx..x.x.xx..x.', metal), 'snare': ('....X.......X..o', tight), 'hat': 'x.x.x.x.x.x.x.x.'}, fill=fill)
s.beat('B', {'kick': ('x.x.x.x.x.x.x.x.', metal), 'snare': ('....X.......X...', tight), 'ride': 'x.x.x.x.x.x.x.x.'}, fill=fill, name='kit_b')
s.beat('break', {'taiko': 'x...........x...', 'timpani': 'o...............', 'heartbeat': 'x...............'},
       fill={'taiko': 'x...x...x.x.xxxx', 'snare': ('o.o.o.oox.x.xxXX', tight)}, name='far_drums')
s.beat('C D', {'kick': ('xxxx..xxxxxx..xx', metal), 'snare': ('....X.......X.oo', tight), 'ride': 'x...x...x...x...', 'taiko': 'X.......x.......'}, fill=fill, name='kit_c',
       levels={'taiko': -2})
s.hit('A B A2 C D', cymbal, at=[1, 5], level=-3)
s.hit('break', boom, at=1, level=-3)
s.lead_in('C', riser, beats=8, level=-7)

s.dynamics({'intro': (-1, 1), 'A': 0, 'B': 1, 'A2': 1, 'break': (-3, 0), 'C': 1, 'D': 2})
s.duck('harmony', by='drums', depth=2.0).duck('bass', by='drums', depth=2.0)
s.echo(.75, .3)

if __name__ == '__main__':
    finish(s, 'boss', space='cathedral', size=.55)

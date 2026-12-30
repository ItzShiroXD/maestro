"""Calm exploration: a snow field at first light. Slow, soft, much space, a tune that can be hummed.

What makes it restful: 70 bpm, chords with added notes and few of them, one instrument singing at a time,
the tune breathing at every phrase end, no drum kit, and a mix that is quiet on top.
"""
from common import finish
from maestro2 import *

s = Score('First Light on Snow', bpm=70, meter=4, key='D major', seed=11)
s.form('A:8 B:8 A2:8 C:8')
s.chords('A A2', 'Dadd9 | F#m7 | Gmaj9 | D/F# | Em9 | Bm7 | Gmaj7 | A7sus4')
s.chords('B', 'Bm9 | Gmaj7 | D/F# | Asus4:2 A:2 | Bm7 | Em9 | Gmaj7 | A7sus4:2 A7:2')
s.chords('C', 'Gmaj9 | A/G | F#m7 | Bm7 | Em9 | F#m7 | Gmaj9 | A7sus4')

theme = '''p F#5:1.5 E5:.5 A5:2 | F#5:1.5 E5:.5 C#5:2, | D5:1.5 E5:.5 B4:2 | A4:3, r:1 |
           mp G5:1.5 F#5:.5 B5:2 | A5:1.5 F#5:.5 D5:2, | > E5:1 F#5 G5 F#5 | p E5:3, r:1'''

s.arp('A', piano, '0 2 3 5 4 2 3 2', step=.5, register='D3', felt=.8, level=1)
s.arp('B', harp, '0 2 4 5 6 5 4 2', step=.5, register='B2', level=0)
s.arp('A2', piano, '0 2 4 6 5 4 3 2', step=.5, register='D3', felt=.5, level=0)
s.arp('C', piano, '0 2 4 . 5 . 3 .', step=.5, register='D3', felt=1.0, level=0)

s.pad('A C', glass_pad, voices=3, register=('A3', 'E5'), level=-5)
s.pad('B A2', strings, voices=4, register=('D3', 'D5'), attack=.8, bright=.35, level=-1)
s.pad('A2.1', choir, voices=3, register=('D4', 'D5'), open_vowel=.1, attack=1.2, level=-6)
s.bass('B A2', cello, 'R:4', register=('D2', 'D3'), level=-4)
s.bass('A C', bass_pluck, 'R:4', register=('E1', 'D2'), level=-6)

s.line('A', flute, theme, echo=.2)
s.line('B', clarinet, '''mp D5:3 C#5:1 | B4:2, D5:1 F#5:1 | A5:3 F#5:1 | E5:3, r:1 |
                         D5:1.5 C#5:.5 F#5:2 | G5:1.5 F#5:.5 E5:2, | < D5:1 E5 F#5 B5 | mf A5:2 > G5:2''', level=-1)
s.line('A2', violin, theme.replace('p F#5', 'mf F#5').replace('mp G5', 'f G5'), level=0, name='violin_theme')
s.line('A2', flute, '''p r:4 | A5:1 C#6 E6:2, | r:4 | F#5:1 A5 D6:2, | r:4 | F#6:3, r:1 | r:2 B5:2 | D6:1 C#6 B5 A5''',
       level=-6, name='flute_answer', echo=.35)
s.line('C', celesta, '''p F#5:1.5 E5:.5 B5:2 | A5:1.5 G5:.5 E5:2, | r:1 C#5:1 E5 A5 | F#5:3, r:1 |
                        G5:1.5 F#5:.5 B5:2 | A5:1.5 F#5:.5 C#5:2, | pp D5:1.5 E5:.5 B4:2 | r:4''', echo=.4, level=2)

s.beat('B A2', {'sleigh_bells': 'x.......o.......', 'brush': '....o.......x...'}, levels={'brush': -3})
s.hit('A2 C', triangle, at=1, level=-9)
s.lead_in('A2', cymbal_swell, beats=4, level=-9)
s.dynamics(A=(-2, -1), B=(-1, 0), A2=(0, 1), C=(2, 1))
s.echo(1.5, .35)

if __name__ == '__main__':
    finish(s, 'calm', space='hall', size=1.2)

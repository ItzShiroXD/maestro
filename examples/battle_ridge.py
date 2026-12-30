"""An ordinary fight: quick, bright-edged, forward. It must survive being heard two hundred times.

What keeps it moving: strings in sixteenths under a tune in long notes, a bass that pushes on the off-beat,
fills at section ends, and one section (C) that lets go so that the last one can hit.
"""
from common import finish
from maestro2 import *

s = Score('Blades on the Ridge', bpm=152, meter=4, key='E minor', seed=8)
s.form('A:8 B:8 A2:8 C:8 D:8')
s.chords('A A2', 'Em | Em/D | Cmaj7 | D | Em | G | Am7 | Bsus4:2 B:2')
s.chords('B', 'C | D | Bm7 | Em | Am7 | D/F# | G | B7')
s.chords('C', 'Am9 | % | Em/G | % | Fmaj7 | % | B7sus4 | B7')
s.chords('D', 'C | D | Em | G/B | C | D | F | B7')

theme = '''f E4:1.5 G4:.5 B4:2 | A4:1.5 G4:.5 F#4:1 D4:1, | E4:1.5 G4:.5 C5:1 B4:1 | A4:3, r:1 |
           B4:1.5 G4:.5 E5:2 | D5:1.5 C5:.5 B4:1 G4:1, | A4:1 C5 B4 A4 | F#4:2 D#4:2'''

s.arp('A A2 D', spicc, "0! 2 1 2 3 2 1 2", step=.25, register='E3', tones=3, level=2)
s.arp('B', spicc, "0! 1 2 1 3! 1 2 1", step=.25, register='G3', tones=3, level=2)
s.arp('C', pizz, '0 . 2 . 3 . 2 1', step=.5, register='E3', level=1)
s.bass('A A2 B D', strings, "R!:.75 R:.75 R:.5 R!:.75 R:.75 a:.5", register=('E1', 'G2'), attack=.02, release=.08, bright=.7,
       name='low_strings', level=0, vibrato=.2)
s.bass('C', cello, 'R:4', register=('D2', 'E3'), level=-3)
s.comp('A B', low_brass, 'X..x..x.........', step=.25, voices=3, register=('E2', 'E4'), level=-3)
s.comp('A2 D', low_brass, 'X..x..x.x.......', step=.25, voices=4, register=('E2', 'G4'), level=0)
s.pad('B D', horns, voices=3, register=('E3', 'B4'), level=-3)
s.pad('C', strings, voices=4, register=('E3', 'E5'), attack=.5, bright=.4, level=0)
s.pad('D', choir, voices=3, register=('G4', 'C6'), open_vowel=.8, attack=.15, level=-4)

s.line('A', horns, theme, level=1, name='horn_theme')
s.line('A2', horns, theme, level=0, name='horn_theme_again')
s.line('A2', trumpets, theme, harmony=(2,), level=-3, name='trumpet_theme')
s.line('A2', violin, theme, octave=1, level=-3, name='violin_theme')
s.line('B', violin, '''mf G5:3 E5:1 | F#5:1.5 G5:.5 A5:2, | D5:1.5 E5:.5 F#5:2 | G5:1 F#5 E5 B4, |
                       C5:1 E5 A5 G5 | F#5:1.5 E5:.5 D5:2, | < B4:1 D5 G5 B5 | f A5:2 F#5:1 D#5:1''', harmony=(-2,), level=0)
s.line('C', viola, '''p E4:3 C5:1 | B4:3, r:1 | G4:3 B4:1 | A4:1 G4 E4:2, | mp A4:3 E5:1 | C5:3, r:1 | < E4:1 F#4 A4 B4 | f F#4:2 D#4:2''', level=1)
s.line('D', trumpets, '''f G5:1.5 E5:.5 C5:2 | A5:1.5 F#5:.5 D5:2, | B4:1 E5 G5 B5 | ff B5:1.5 A5:.5 G5:2, |
                         f G5:1.5 E5:.5 C6:2 | B5:1 A5 F#5 D5, | A5:1.5 G5:.5 F5:1 C5:1 | D#5:2 F#5:2''', harmony=(-2,), level=0, name='trumpet_top')

fill = {'snare': 'x.xxx.xxX.X.xxxx', 'tom_mid': '....x.....x.....', 'tom_low': '........x...x.x.', 'crash': '................'}
s.beat('A A2 B', {'kick': 'x.....x.x..x....', 'snare': '....X..o....X..o', 'taiko': 'x.....x.........', 'shaker': 'x.x.x.x.x.x.x.x.'}, fill=fill,
       levels={'taiko': -3})
s.beat('C', {'rim': '....x.......x..o', 'taiko': 'x...............', 'shaker': 'x.x.x.x.x.x.x.x.'},
       fill={'snare': 'o.o.o.o.x.x.xxXX', 'taiko': 'x.......x...x...'}, levels={'taiko': -4}, name='light_drums')
s.beat('D', {'kick': 'x..x..x.x..x..x.', 'snare': '....X..o....X.oo', 'taiko': 'X.....x.x.....x.', 'hat': 'x.x.x.x.x.x.x.x.'}, fill=fill, name='full_drums')
s.hit('A A2 B D', cymbal, at=1, level=-3)
s.lead_in('D', cymbal_swell, beats=4, level=-3)
s.lead_in('A2', reverse_cymbal, beats=2, level=-6)
s.dynamics(A=-1, B=0, A2=1, C=(-1, 2), D=2)
s.duck('motion', by='drums', depth=1.5)

if __name__ == '__main__':
    finish(s, 'battle', space='chamber', size=1.1)

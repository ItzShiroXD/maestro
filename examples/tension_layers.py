"""High tension in three layers that a game can fade while it plays: unseen -> searched for -> found.

All stems have the same length and start together, so the engine plays them in step and only moves volumes:
    calm    always on           alert   when something is near           danger   when it has seen you
What makes it tense: a pulse with no melody on top of it, a semitone that never resolves (Db over C),
silence at the end of phrases, and high sounds without a clear pitch. Nothing in it is loud.
"""
from common import finish
from maestro2 import *

s = Score('Under the Door', bpm=88, meter=4, key='C phrygian', seed=5)
s.form('A:8 B:8 C:8')
s.chords('A', 'Cm | % | Dbmaj7/C | % | Cm | % | Bbm/C | Dbmaj7/C')
s.chords('B', 'Cm | Cm | Ab/C | Dbmaj7/C | Fm/C | Fm/C | Dbmaj7 | G7b9')
s.chords('C', 'Cm | Dbmaj7/C | Cm | Ebm/Bb | Abmaj7 | Fm | Dbmaj7 | G7b9')

# calm: the room itself
s.bass('*', sub, 'R:4', register=('C1', 'C2'), attack=.6, release=.8, bus='calm', level=-3)
s.pad('*', strings, voices=3, register=('G3', 'Eb5'), bright=.2, attack=1.4, release=1.4, bus='calm', level=-3)
s.hit('A C', waterphone, at=[3], note=None, bus='calm', level=-9)
s.hit('B', waterphone, at=[5], note=None, f=277.18, bus='calm', level=-9)
s.hit('*', glass, at=['2:3', '6:3'], note='G5', beats=5, bus='calm', level=-9, pan=.4)
s.line('*', music_box, 'p r:4 | r:2 G5:1 Ab5:.5 G5:.5 | r:4 | r:3 Db5:1 | C5:2 r:2 | r:4 | r:2 Eb5:1 Db5:1 | r:4',
       bus='calm', level=-9, echo=.5, pan=-.3)

# alert: a pulse, and something moving
s.beat('*', {'heartbeat': 'x.......', 'rim': '...o......o..o..'}, step=.5, bus='alert', levels={'rim': -4})
s.bass('*', pizz, "R!:1 .:.5 R:.5 .:1 a:.5 R:.5", register=('C2', 'C3'), bus='alert', level=-1, name='low_pizz')
s.arp('B C', spicc, "0' . 0 1 0' . 2 1", step=.5, register='C4', tones=3, bus='alert', level=-3, bright=.4)
s.line('B', bassoon, 'mp r:2 G2:1.5 Ab2:.5 | G2:3, r:1 | r:2 Ab2:1.5 C3:.5 | Db3:3, r:1 | r:2 C3:1.5 Db3:.5 | C3:3, r:1 | r:2 F2:1 Ab2 | G2:3, r:1',
       octave=1, bus='alert', level=-3)

# danger: it has seen you
s.pad('*', tremolo, voices=3, register=('C4', 'C6'), bright=.6, bus='danger', level=-1)
s.beat('*', {'taiko': 'X..x..x.X..x.xx.', 'tom_low': '......x......x..', 'anvil': '........o.......'}, step=.25, bus='danger',
       levels={'anvil': -8, 'taiko': -2})
s.comp('*', low_brass, 'X--.......x.....', step=.5, voices=3, register=('G2', 'Eb4'), bus='danger', level=1)
s.hit('B', cluster, at=7, beats=8, rise=2.0, bus='danger', level=-6)
s.lead_in('C', riser, beats=8, bus='danger', level=-10)

s.dynamics(A=(-3, -1), B=(-1, 1), C=(0, -3))
s.echo(.75, .5, 2000)

if __name__ == '__main__':
    finish(s, 'tension', stems=True, space='cave', size=.8)

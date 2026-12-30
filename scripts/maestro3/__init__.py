"""Maestro 3.0: compose, perform, mix and master original game music and sound effects with Python and NumPy.

    from maestro3 import *

Upgrades over Maestro 2.0 (preserved alongside as `maestro2`):
- Legato ensemble phrasing on strings, strings_high, horns, trumpets, low_brass, war_horns and choir
- Multi-formant vowel-morphing choir with optional syllable onsets
- Grand piano with sympathetic pedal resonance & undamped high register
- Tube-driven symphonic-rock guitars, electric_bass, brass_stab, synth_arp, cinematic_drop
- Velocity-layered snare rimshots & hi-hat choke groups
- Per-section key modulations, meter changes, expressive articulations (^ / \\ v) & continuous automation
- Per-bus rooms, band-limited sidechain (dynamic EQ), bus compression with transient punch & fast draft mode
"""
__version__ = '3.0'

from .dsp import *          # noqa: F401,F403
from .core import VOICES, voice                     # noqa: F401
from .voices import *       # noqa: F401,F403
from .drums import *        # noqa: F401,F403
from .mix import SPACES, Master, Mix, encode_audio, metrics, room, write_wav      # noqa: F401
from .profiles import PROFILES, Profile             # noqa: F401
from .score import Score                            # noqa: F401
from .theory import Chord, Key, chord, transpose_chords, vary         # noqa: F401
from . import sfx                                   # noqa: F401

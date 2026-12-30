"""Maestro 2.0: compose, perform, mix and master original game music and sound effects with Python and NumPy.

    from maestro2 import *

Start with `Score` for music and `sfx` for effects. `Mix` and the voices can also be used directly, in the style of 1.0.
"""
__version__ = '2.0'

from .dsp import *          # noqa: F401,F403
from .dsp import SR, ahr as _env, axis as _t       # noqa: F401   (names used by Maestro 1.0 scripts)
from .core import VOICES, voice                     # noqa: F401
from .voices import *       # noqa: F401,F403
from .drums import *        # noqa: F401,F403
from .mix import SPACES, Master, Mix, encode_audio, metrics, room, write_wav      # noqa: F401
from .profiles import PROFILES, Profile             # noqa: F401
from .score import Score                            # noqa: F401
from .theory import Chord, Key, chord, vary         # noqa: F401
from . import sfx                                   # noqa: F401

"""A small effects pack for a snowy action game, tuned to the key of 'First Light on Snow' (D major).

World sounds are written in mono so the engine can place them; menus and jingles stay stereo. Repeated sounds
get several takes. Each file name says what triggers it.
"""
from common import OUT
from maestro2 import SR, sfx

FOLDER = OUT / 'sfx_pack'

world = {
    'step_snow': (sfx.footstep, {'surface': 'snow'}, 6),
    'jump': (sfx.jump, {'surface': 'snow'}, 3),
    'land': (sfx.land, {'surface': 'snow'}, 3),
    'dash': (sfx.dash, {'element': 'ice'}, 3),
    'sword_swing': (sfx.slash, {'weight': .5}, 4),
    'sword_hit': (sfx.hit, {'material': 'flesh', 'weight': .55}, 4),
    'sword_on_ice': (sfx.hit, {'material': 'ice', 'weight': .55}, 3),
    'parry': (sfx.clash, {'weight': .6}, 3),
    'frost_charge': (sfx.charge, {'element': 'ice', 'dur': 1.0}, 1),
    'frost_cast': (sfx.cast, {'element': 'ice', 'root': 'D5'}, 3),
    'frost_impact': (sfx.impact, {'element': 'ice', 'weight': .7}, 3),
    'ice_warning': (sfx.crack, {'material': 'ice'}, 3),
    'ice_breaks': (sfx.shatter, {'material': 'ice', 'weight': .6}, 2),
    'chest': (sfx.chest, {'root': 'D5'}, 1),
}
flat = {**{f'ui_{k}': (sfx.ui, {'kind': k, 'root': 'D5'}, 1) for k in ('move', 'confirm', 'cancel', 'error', 'open', 'close')},
        **{f'coin_run_{k + 1}': (sfx.pickup, {'kind': 'coin', 'step': k, 'root': 'D5'}, 1) for k in range(5)},
        'jingle_item': (sfx.jingle, {'kind': 'item', 'root': 'D5'}, 1),
        'jingle_secret': (sfx.jingle, {'kind': 'secret', 'root': 'D5'}, 1)}


@sfx.effect('big', space='open')
def giant_step(rng, weight=1.0):
    """A sound of your own: stack recipes (or the parts in sfx.py). The decorator trims, levels and places it."""
    take = int(rng.integers(1000))
    return sfx.stack(int(1.6 * SR),
                     sfx.hit('stone', weight=weight, raw=True, variant=take),
                     (sfx.land('snow', 1.0, raw=True, variant=take), 0.02, -3),
                     (sfx.crack('ice', raw=True, variant=take), 0.12, -14, 0.3))


world['giant_step'] = (giant_step, {}, 3)

if __name__ == '__main__':
    rows = sfx.save_set(FOLDER / 'world', world, mono=True) + sfx.save_set(FOLDER / 'flat', flat)
    sfx.save_bed(FOLDER / 'ambience_blizzard', 'blizzard', seconds=30, strength=.6)
    for r in rows:
        print(f"{r['file']:24}{r['seconds']:6.2f} s {r['loudness']:7.1f} LUFS   {r['role']}")
    print(f'{len(rows)} sounds and a bed in {FOLDER}')

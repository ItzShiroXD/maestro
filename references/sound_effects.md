# Sound effects and ambience

```python
from maestro2 import sfx
x = sfx.cast('fire', weight=.8, variant=1)                    # stereo audio, trimmed and levelled
sfx.save(x, 'out/fireball', mono=True, ogg=True)
print(sfx.settings('cast'))                                   # what a recipe can be told
```

Every recipe also takes `variant` (0, 1, 2 ... are different takes), `space` (a room, or `None` for dry), `size` of the
room, and `level` in dB beside the default for its role.

## Making a set

1. **List the events first**, from the game's code: what triggers, how often, how long the animation lasts, and whether
   the engine places the sound in the world.
2. **Rank them.** The player's own successes and dangers are loudest and clearest; steps and cloth are nearly felt, not heard.
3. **Separate them by length, pitch and noise.** Two sounds that happen together must differ in at least two of these:
   a swing (air, mid, 150 ms) and its hit (low thump plus crack, 100 ms) are heard as two events.
4. **Takes.** One for UI, jingles and rare events; three for attacks and hits; five or six for steps.
5. **Mono for sounds in the world, stereo for UI, jingles and beds.** A dry sound suits an engine that adds its own reverb.
6. **Tune to the music.** Give `root=` the key of the area or the game's main theme. Pitched sounds that ring in the wrong
   key are the commonest reason a mix feels cheap.
7. Render, run `python scripts/analyze_audio.py out/sfx/*.wav --as sfx`, and listen in the game over the music.

```python
sfx.save_set('out/sfx', {
    'step_stone': (sfx.footstep, {'surface': 'stone'}, 6),    # name: (recipe, settings, how many takes)
    'sword_swing': (sfx.slash, {'weight': .5}, 4),
    'hit_armor': (sfx.hit, {'material': 'armor'}, 3),
    'ui_confirm': (sfx.ui, {'kind': 'confirm', 'root': 'G5'}, 1),
}, mono=True)
```

Default loudness by role (loudest 0.4 s, LUFS): UI -29, steps -31, movement -27, pickups -25, doors and objects -23, spells -20,
hits -19, explosions -14, jingles -18. A set therefore arrives balanced; set the final level in the game.

## Recipes

<!-- recipes -->
| Recipe | What | Settings |
|---|---|---|
| `whoosh` | Something passing fast through air: dodges, swings, thrown things. `weight` 0 a dagger .. 1 a giant hammer. | `weight=0.4, dur=None` |
| `slash` | A blade cutting: air, edge and a thin ring of steel. `metal` 0 = claw or wind, 1 = long bright sword. | `weight=0.5, metal=0.6` |
| `hit` | An impact on a material: flesh slime wood stone metal armor glass ice crystal plant. | `material='flesh', weight=0.5` |
| `clash` | Steel on steel: a parry, a block, crossed swords. Bright strike and a long ring. | `weight=0.5` |
| `shield_block` | A blow stopped by a shield or guard: dull, heavy, and clearly not a hit. | `material='wood', weight=0.6` |
| `explosion` | A blast: crack, fireball and rolling debris. `scale` 0.2 a firecracker .. 1 a castle. | `scale=0.6` |
| `shot` | A projectile leaving: 'laser', 'bow', 'cannon', 'bullet' or 'orb'. | `kind='laser'` |
| `cast` | A spell leaving the hand: a pulse of tone, a rush of air and the element trailing off. | `element='arcane', weight=0.4, root='D5'` |
| `charge` | Power gathering, rising to the moment of release. Cut it or play `cast` when the player lets go. | `element='arcane', dur=1.2, root='D4'` |
| `impact` | A spell landing: a body, a burst and what the element leaves behind. | `element='arcane', weight=0.6, root='D4'` |
| `heal` | Recovery: a warm rising chord with sparkle. In the root's major key so it can match the music. | `root='D5'` |
| `buff` | A status change: rising for a boon, falling (`down=True`) for a curse. | `root='D4', down=False` |
| `teleport` | Vanishing (air drawn in, then gone) or, with `arrive=True`, appearing. | `arrive=False` |
| `footstep` | One step, heel then toe: stone wood grass dirt sand snow metal water leaves. Use four or more variants. | `surface='stone', weight=0.5` |
| `jump` | Leaving the ground: a push and a lift of air. `cute` adds a rising blip for arcade games. | `weight=0.3, surface='stone', cute=0.0` |
| `land` | Coming down: both feet, the body's weight and what the ground does. | `surface='stone', weight=0.5` |
| `dash` | A burst of speed with a trace of an element. | `element='wind', dur=0.32` |
| `door` | A door: latch, creak or scrape, and a heavy stop. | `material='wood', closing=False` |
| `lever` | A switch thrown: ratchet clicks and a solid stop. | `material='metal'` |
| `chest` | A chest opening: catch, lid, and a first glint of what is inside. Follow with jingle('item'). | `root='D5'` |
| `splash` | A body entering water: slap, spray and bubbles closing. | `weight=0.5` |
| `shatter` | Something breaking for good: the crack, then a fall of pieces. glass ice crystal stone wood. | `material='glass', weight=0.5` |
| `crack` | A warning: ice, stone or wood starting to give way. | `material='ice'` |
| `thunder` | Lightning's sound: a tearing crack when `near`, a long roll when far. | `near=0.6` |
| `machine` | Moving machinery: 'gate' chains and a stop, 'gears' turning, 'lift' hum with a clunk. | `kind='gate', dur=1.6` |
| `ui` | Menus: move confirm cancel error open close tick equip buy save. `root` tunes the set to the game's key. | `kind='confirm', root='D5', soft=0.6` |
| `pickup` | Collecting: coin gem orb heart key ammo. Raise `step` for each one in a row and the run climbs a scale. | `kind='coin', step=0, root='D5'` |
| `jingle` | A few played notes: item ability secret quest levelup victory gameover rest warning. Lower the music under it. | `kind='item', root='D5', space='hall'` |

Materials: flesh slime wood stone metal armor glass ice crystal plant.  
Elements: fire ice lightning water wind earth light dark poison arcane.  
Surfaces: stone wood grass dirt sand snow metal water leaves.  
Jingles: item ability secret quest levelup victory gameover rest warning.
<!-- /recipes -->

## Building your own

Layer an attack (what touches), a body (how big), and a tail (where, and what it is made of). Stack finished recipes, or
use the engine's parts: `modal`, `banded`, voices, and anything in NumPy.

```python
from maestro2 import SR, sfx

@sfx.effect('hit', space='room')                              # the role sets its level
def frozen_shield(rng, weight=.7):
    """A blow on a shield of ice that begins to give way."""
    take = int(rng.integers(1000))
    return sfx.stack(int(.9 * SR),
                     sfx.shield_block('metal', weight=weight, raw=True, variant=take),
                     (sfx.hit('ice', weight=weight, raw=True, variant=take), .005, -4),     # audio, seconds, dB, pan
                     (sfx.crack('ice', raw=True, variant=take), .06, -9))

sfx.save_set('out/sfx', {'frozen_shield': frozen_shield}, variants=3)
```

- `raw=True` gives a layer without trimming, room or level, for stacking.
- Keep the first 5 ms for the loudest event. Air before a blow belongs to the swing, not the hit.
- Bigger is lower, longer and slower to bloom, not just louder. Magic is a pitched part plus an unpitched one.
- A charge must be cut anywhere without harm: loop its last part in the engine or fade 30 ms when the button is let go.
- Danger warnings need a clear attack between 1 and 4 kHz and a shape nothing else in the game has.

## Ambience

```python
sfx.save_bed('out/ambience/mountain', 'wind', seconds=45, strength=.4)      # seamless WAV and OGG
bed = sfx.bed('rain', 40, strength=.6)
```

Kinds: <!-- beds -->wind blizzard rain storm river waves underwater fire cave forest night swamp city_hum machine drone dread void<!-- /beds -->.

- 25-60 seconds, so no gust is recognised when it returns. Two beds of different lengths (31 s and 44 s) never line up again.
- Beds carry the place; single events (a drip, a bird, a chain) are separate short sounds the game plays at random times.
- A bed is quieter than music by about 8-12 dB. Where the bed is loud on purpose, as in a storm, thin the music out.

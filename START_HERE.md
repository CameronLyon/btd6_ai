# BTD6 bot - quick orientation

A Python bot that plays Bloons TD 6 on its own (Windows). It reads the screen (screenshots + OCR), clicks and
presses keys like a player, and learns from its own games with a small **masked Double-DQN written in NumPy**
(no PyTorch, no GPU). It works through a campaign: every Beginner map x every mode, using the hero Silas.

This zip has the source and the trained brain (below). It has no replay buffer and no run logs.
`README.md` is the very first version of the project and is out of date in places (it says ~33 actions, no hero,
not tested against the real game). Trust this file and the module docstrings instead.

## The trained brain

`runs/skull_tweak__hard_chimps/` is the run for Skull Tweak on Hard / CHIMPS, the one the bot was training when this was
packed:

* `model.npz` - the network: 169 inputs, two hidden layers of 128, 866 outputs (one per action), plus the target network and the
  optimizer state. It has seen 473 games in this run (257k updates) on top of a warm start from earlier maps.
* `knowledge.json` - what it worked out about the game: prices, which spots fail, pops per $1000 per spot, tower and
  upgrade path, which openings got past the first rounds. (Everything keyed by a slot number is only meaningful for this map.)
* `episodes.csv` - one row per game: rounds reached, return, and the final towers as `name@slot` followed by the three path tiers.

The 866 outputs are laid out as: 0 start the round, 1-27 buy tower type t (unused now), 28-108 upgrade path p of tower type t,
109 merge, 110-136 set a tower type's targeting, 137-865 buy tower type t on slot s (27 types x 27 slots, index 137 + t*27 + s).
The tower order is `TOWER_LIST` in `btd6ai/campaign.py`.

To look at it:

```python
import numpy as np
z = np.load("runs/skull_tweak__hard_chimps/model.npz")
print(int(z["episodes"]), int(z["updates"]), z["net0"].shape, z["net2"].shape)   # weights are net0..net5, target net tgt0..tgt5
```

The replay buffer (the 50k stored transitions it trains from) is left out because it is about 50 MB. The bot starts a new one when
it resumes, which works but costs a few hundred steps of warm-up.

## Where things are

| File | What it is |
|---|---|
| `train.py` | The training loop (one game = one episode), the end-of-game "lessons", and the campaign launcher |
| `btd6ai/buildmodel.py` | The bot's picture of its own defence, the action space, the action mask and what it learns about spots and upgrade paths |
| `btd6ai/dqn.py` | The network, replay buffer, n-step returns, saving and resuming |
| `btd6ai/envbase.py` | Reward bookkeeping shared by the real game and the simulator |
| `btd6ai/real_env.py`, `game_io.py` | Everything that touches the real game: screen capture, OCR, mouse and keyboard |
| `btd6ai/sim_env.py` | A fake game for smoke tests (not BTD6) |
| `btd6ai/campaign.py` | The map and mode tables and the menu navigation for the medal campaign |
| `btd6ai/prices.py` | Tower and upgrade price table |
| `btd6ai/slotscan.py`, `trackscan.py` | Finds the tower spots ("slots") on a new map |
| `btd6ai/config.py` | Default settings, including every reward value (the `reward` section) |
| `selftest.py` | The test suite (no game needed) |

## How a decision works

The network picks one action per step: start the next round, buy tower type X **on slot S**, upgrade path P of
tower type X, merge (Beast Handler), or set targeting. A mask removes illegal actions (not enough money,
no free slot, path locked and so on). The code decides the rest: which specific tower gets an upgrade, the clicks, the
price checks, and a rule that forces the most expensive upgrade when the bot sits on enough money to buy any upgrade and does not.

The reward is mostly +1 per round survived, a penalty for losing (bigger the earlier it happens) and a bonus for
winning, plus bonuses for reaching tier 4 and tier 5, an end-of-game bonus for tier-5 towers, and a penalty
for towers that finish with 0 pops (charged at 1 point per dollar spent on them). The numbers are in `btd6ai/config.py`.

The bot also keeps notes between games in `knowledge.json`, per run: measured prices, spots that fail,
and how many pops per $1000 each tower popped on each spot and path.

## Trying it

```
pip install -r requirements.txt
python selftest.py                       # no game needed; about 160 checks
python train.py --sim --episodes 200     # trains on the fake game, writes to runs/
```

Playing the real game needs Windows and BTD6 on the primary monitor. Clicks recorded in `config.json`
are converted from the calibration screen to the screen the game is on now. Map spots are still aligned
from the empty map, because BTD6 places the map separately from the HUD.

# Distributed trainer

Several PCs can play on their own and send finished games to one server-owned model per map. Standalone play is unchanged: `00_btd6_standalone.bat` or `python train.py` still trains the brain in `runs/<run_name>/`.

## Launch

| File | What it does |
| --- | --- |
| `00_btd6_standalone.bat` | Writes the launch flag off and opens the panel. This PC trains and saves its own brain. |
| `00_btd6_distributed.bat` | Writes the launch flag on and opens the panel. The server owns the brain. |
| `00_btd6_mock_server.bat` | Starts the local stand-in server on port 8765. It is for development, not the real trainer server. |

The panel checkbox "Distributed — server owns the brain" applies the next time you press Start. It does not flip a game that is already running. `--distributed` and `--standalone` do the same thing from a terminal.

Set `distributed.base_url` in `config.json` to `http://<Tailscale IPv4>:8765` with no `/api/v1` on the end. Every field is listed in `distributed.template.json`. The defaults stay off, so an existing `config.json` keeps training locally until you opt in.

The first time this PC connects, the server can answer 403 until you approve that device. The same identity is kept and retried. Copying `runs/_distributed/identity.json` onto another PC makes the second machine look like the first one, and the server rejects the token mismatch. The sample zip under `protocol/v1/` is for the mock server only.

The first distributed session should be Skull Tweak, Test mode, with the hero the server publishes. Leave `distributed.hero` empty.

A full map calibration is separate from a terrain sweep. The operator prepares the empty one-round challenge, the server assigns the job, and this PC scans only after **Scan prepared challenge**. That one scan grabs the game frame, registers it to the assigned map, and only then claims the job. Terrain probes use 1.5 times the published lattice spacing, then expand those samples onto the published grid. After the terrain probes, the trainer starts the round, waits 20 seconds for the track to fill, takes 10 screenshots, and then analyzes those shots. Capture stops after the tenth screenshot. The trainer does not create the challenge and does not invent the 64 slot positions. After the server publishes that layout, the next game uses 64 slots and 1934 actions. Until then the published 32-slot brain stays in force. An unknown map connects with no map id so the idle link can receive the assignment. Restart the panel after this update so it loads the new scan controls.

## Where files go

Distributed data is only under `runs/_distributed/`, which git ignores because it holds the device token.

```
runs/_distributed/identity.json          device UUID and trainer token
runs/_distributed/kill.latch             set by a kill; only this PC can clear it
runs/_distributed/maps/<map_id>/local/   logs, notes, a working knowledge copy
runs/_distributed/maps/<map_id>/model/   verified server weights
runs/_distributed/maps/<map_id>/knowledge/
runs/_distributed/maps/<map_id>/geometry/
runs/_distributed/maps/<map_id>/games/   one zip per finished game
runs/_distributed/maps/<map_id>/queue/   upload journal
runs/_distributed/maps/<map_id>/held/    packets the server held or rejected
```

`runs/skull_tweak__test/` is the standalone brain. Distributed mode does not read it and does not write it. Shared-folder import and export (`pool.py`) are skipped for a distributed run.

## What this PC no longer does

While distributed mode is running the optimizer does not step, output biases are not edited, and checkpoints are not saved over the standalone files. The published `.npz` is loaded into memory for inference. A newer file that arrives mid-game is staged and becomes active on the next game. Exploration can still change locally.

Monkey Knowledge is off. Campaign progression is skipped. Scoring stays the live ledger: 1 per round, 1.1 for a perfect round, +50 win, −20 loss, ±0.1 per life. Job grades are not added.

If the server has no model whose fingerprint matches this map, the client waits. It will not start from a random brain or from the standalone checkpoint.

If the link drops and this PC has already verified a model, play can continue on that cache (`allow_offline_cache`). A brand-new install with nothing verified waits. A download whose hash does not match is discarded; the previous file stays, and a new connected game is blocked until a good copy arrives.

## Controls

The panel shows trainer name, connection, map, mode, hero, round, lives, money, task, exploration, the active and pending model, last sync, and outstanding uploads. It also keeps calibration, Start, and the server actions: Stop, Resume, Skip round, Kill, Sync, Screenshot, plus an exploration percent. After a game upload the trainer waits until the receipt is accepted or rejected. `additional_review` rereads the named towers and does not start the next game.

F10 and the mouse-in-the-corner stop still end the process on their own. They do not clear a kill latch. The watchdog will not skip a round or interrupt while the session is paused or killed.

Stop and Resume pause the automation. The match in the game can keep going. Skip round presses start once, only when the game is idle between rounds. Kill halts input immediately and latches. The latch survives a restart. The server or Clear kill on this PC can drop it, and you still have to press Resume afterward.

A remote kill cannot reach this PC while it is offline. The status line says so and shows the last heartbeat. If the server disconnects, the remote buttons are marked stale. Local F10 still works.

## If the disk fills up

A failed write leaves the previous zip or model in place. The journal may stay in memory. Unconfirmed games are not deleted and are not marked trained.

## Checks

`python selftest_distributed.py` runs the protocol checks against the mock server and writes `protocol/v1/sample_game.zip`. `python selftest.py` is the existing trainer regression. See the notes in the handoff for the failures that already exist on the standalone game-IO tests.

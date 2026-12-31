# BTD6AI trainer protocol v1

Confirmed by the server on 2026-12-17. The client follows that confirmation. Examples of the bodies are in `protocol/v1/examples.json`. A sample finished game is `sample_game.zip` with `sample_manifest.json`.

The live base URL is `http://<Tailscale IPv4>:8765` with no path suffix. HTTP and `ws://` are the transport on that private network. A new trainer stays on its saved device id and token and waits out HTTP 403 until the host approves it. HTTP 401 means the token is revoked. Do not copy `runs/_distributed/identity.json` between PCs. Do not upload the sample zip or other synthetic packets to the live learner.

All paths are under `/api/v1`. Bodies are UTF-8 JSON. Times are UTC `YYYY-MM-DDTHH:MM:SSZ`. IDs are UUIDs. Digests are lowercase SHA-256 hex. The canonical byte string for a JSON hash is `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)` encoded as UTF-8.

Transport is HTTP and WebSocket. `base_url` `http://…` uses `ws://…/api/v1/live`. `https://…` uses `wss://`. The mock speaks plain HTTP on port 8765. The client sends `Authorization: Bearer <trainer_token>` on every call, including register. Do not log the token or the register body.

## Who owns what

The server owns auth, map folders, durable ingestion, dedup, training, the published model, the Discord feed, and the dashboard. The trainer owns local play, calibration, observation encoding, inference, telemetry, the upload journal, model activation, and the local window.

In distributed mode the client keeps action selection, reward attribution, and replay construction. It does not call `learn()`, `shove()`, or `save()`. It does not overwrite `runs/<run_name>/`. Distributed files live in `runs/_distributed/`, which is gitignored.

## Brain the two sides must share

Measured on this machine after the hero is applied to `config.json` (Skull Tweak, Test, Silas):

| Piece | Value |
| --- | --- |
| Inputs | 392 = 7 + 5×28 + 28 targeting + 9 threats + 16×13 board, until the server advertises v2. V2 is 1144 = the same 392 prefix plus 64×13 board records and 64×2 age channels. The legacy fingerprint stays exact until that advertisement. |
| Hidden | 128, 128 |
| Outputs | 1038 = 2 + 4×28 + 28 targeting + 28×32 slot buys, or 1934 after a published 64-slot layout |
| Towers | 28, hero last |
| Slots | 32 until a full calibration is approved, then 64, ordered by index |
| Board | 16 records × 13 features |
| Threats | 9: Camo, Lead, Purple, Ceramic, MOAB, BFB, ZOMG, DDT, BAD |
| Discount | gamma 0.98, N-step 8 |
| Monkey Knowledge | false |

A 26-slot brain is rejected. Reordering towers or slot coordinates changes the fingerprint and blocks automatic learning.

Tower order the client hashes, after `apply_hero`:

`dart_monkey, boomerang, bomb_shooter, tack_shooter, ice_monkey, sniper_monkey, wizard_monkey, banana_farm, glue_gunner, desperado, monkey_sub, monkey_buccaneer, monkey_ace, heli_pilot, super_monkey, ninja_monkey, alchemist, druid, mermonkey, skywarden, spike_factory, monkey_village, engineer, bloonscrapper, beast_handler, mortar, dartling, silas`

`config.json` lists 27 towers. Silas is appended at runtime and is the 28th entry. The server must publish weights in this order.

## Fingerprint

SHA-256 of the canonical body in `btd6ai/dist/protocol.py`. Included: protocol `1`, map id, map revision, mode, hero, ordered tower names, ordered slot `(u, v)` rounded to 6 decimals, observation schema `7+5T+T_target+9_threat+16*13`, hidden sizes, board shape, preprocessing `legacy-screen-normalized-v1`, gamma, n-step, and the scoring block below. Excluded: trainer name, resolution, local offsets, exploration.

Scoring block (live path only; job grades are not applied):

```
round 1.0, perfect_round 1.1, win 50.0, loss -20.0,
per_life_lost -0.1, per_life_gained 0.1, source btd6ai.scoring
```

The example fingerprint for Skull Tweak revision 1, test, silas, the tower order above, and slots `(i/32, 0.5)` is in `examples.json`. A real publish must hash the geometry the server actually serves. Until geometry has arrived the client hashes placeholder slots `(i/n, 0)`. That provisional hash will not match a real model. Sync therefore downloads geometry first, recomputes the fingerprint, then requests the model and knowledge.

## Routes

| Method | Path | Role |
| --- | --- | --- |
| GET | `/health` | `{ok, protocol_version, time}` |
| POST | `/trainers/register` | Idempotent for the same device id and token. 409 if that device id is already stored with a different token. Response: `device_id`, `trainer_id`, `display_name`. Do not require the token to be echoed. |
| POST | `/trainers/connect` | Returns `session_id`, `hero`, `map_revision`, `mode`, `map_id`, `hero_locked`, `server_time`. The client adopts `hero` and rebuilds the tower list. |
| POST | `/trainers/heartbeat` | About every 5 seconds. Response may include `pending_commands` as a fallback when the socket is down. |
| POST | `/trainers/disconnect` | Best effort. `{ok: true}`. |
| POST | `/sync/inventory` | Full inventory of every local map. Response: `models`, `knowledge`, `geometry`, `upload`, `already_stored`. |
| POST | `/sync/import` | Raw legacy body. Headers `X-Kind` (`legacy_replay` or `legacy_knowledge`), `X-Map-Id`, `X-Sha256`, `X-Filename`, `X-Unknown-Ancestry`, plus the run name the inventory request already carried. The client refuses `kind: model`. |
| GET | `/maps/{map_id}` | Geometry bytes. Served for the latest publish of that map even when `fingerprint` is empty. `Content-Type: application/octet-stream`. Headers `X-Sha256`, `X-Revision`. |
| GET | `/models/latest` and `/models/{id}` | Raw `.npz` bytes. Exact fingerprint required, else 404. Headers `X-Sha256`, `X-Model-Id`, `X-Version`. |
| GET | `/knowledge/latest` | Raw UTF-8 JSON bytes. Exact fingerprint required. Header `X-Sha256`. |
| POST | `/games/start` | Optional. A failed start does not cancel the game. A later upload with the same game id is valid. |
| POST | `/games/upload` | Raw `application/zip`. Headers `X-Game-Id`, `X-Map-Id`, `X-Sha256`, `X-Fingerprint`. |
| GET | `/games/{id}/status` | Stored receipt fields. |
| POST | `/games/{id}/reread` | Additional-review pop reread. JSON `{towers:[{name, slot, pops, pops_known}]}`. One reread per game. |
| POST | `/trainers/screenshot` | Raw JPEG or PNG of the current screen. Header `X-Command-ID`. Does not interrupt play. |
| GET | `/live` | WebSocket. Client sends `{"type":"hello","device_id","trainer_token","session_id"}`. Server sends `{"type":"command",...}` or `{"type":"commands","commands":[...]}`. |
| POST | `/commands/{id}/ack` | `{device_id, session_id, action_id, result, reason, applied_at}`. `result` is `applied`, `rejected`, or `timed_out`. |

Mock-only, and not part of the production API: `POST /admin/publish`, `POST /admin/command`.

## Model file

The weight file is a NumPy `.npz` in the existing save layout: `net0`, `net1`, … and optionally `tgt*`. The client copies `net*` and `tgt*` (or copies `net*` into the target if `tgt*` is absent), checks shapes, and replaces Adam with a fresh optimizer. Adam moments in the file are ignored. The client does not write the file back.

Server weights win, including after a rollback to a lower version number. Identical verified bytes are reused and not rewritten. A hash mismatch keeps the previous file, sets a corrupt block, and refuses the next connected game until a later download verifies.

## Geometry

The client reads these fields from the stored JSON:

- `revision` (integer). This is the map revision inside the fingerprint.
- `slots`: one object per slot with `i` (0..31), `u`, `v` in map space. Top-left is (0, 0), bottom-right is (1, 1).
- `field`: `{left, top, width, height}` in the reference screenshot's pixels.
- `reference_screen`: `{w, h}`.

Clicks are scaled from that reference onto the local screen and rounded only at the final click. Legacy network inputs stay screen-normalized. Map-relative coordinates are telemetry only. Occupied cells and removed obstacles stay local to the game and are not a global placement ban.

## Game ZIP

Schema `btd6ai.gamezip.v1`. Members, each canonical JSON plus a newline except the replay:

- `manifest.json` — file digests of the other members, game id, trainer id, device id, map, revision, fingerprint, mode, hero, model id, `replay_partial`. The manifest does not contain its own digest. The zip SHA-256 is the packet hash.
- `metadata.json` — schema, ids, map, fingerprint, mode, hero, model id and sha, start and end, exploration and its changes, client and protocol versions, `monkey_knowledge: false`. Identity is the one captured at game start.
- `replay.npz` — numeric arrays `s, a, r, s2, m2, d, g, n, i` for this game only, in order, after the terminal flush. N-step returns are already applied once inside the agent. Omitted when the ring buffer could not hold the whole game; `replay_partial` is then true.
- `actions.jsonl`, `towers.json`, `pops.jsonl`, `rewards.json`, `knowledge_delta.json`, `result.json`, `diagnostics.json`.
- Optional `highlight.jpg` or `highlight.png`: one field photo from a finished victory or defeat, taken before Review Map. Omitted on abort, crash, tracking loss, timeout, and historical imports. A present photo must be a real JPEG or PNG, 32 to 7680 pixels on each side, and at most 8 MiB. The trainer does not decide whether it becomes the highlighted frame.

`knowledge_delta.json` uses `semantics: replace_changed_keys`. Dict keys send `set` and `removed`. Lists that grew by a matching prefix send `append` of the new tail only. The server must replace those keys. It must not add a cumulative count twice.

`result.json` outcomes: `victory`, `defeat`, `abort`, `crash`, `tracking_loss`, `timeout`. `technical_failure` is true for the last four. `defeat_penalty_applied` is true only for `defeat`. A crash, a lost track, a timeout, or an abort is not a defeat.

`diagnostics.json` flags include `repeated_observation_hash` (8 identical observation hashes in a row), `low_ocr_confidence`, `invalid_action`, `impossible_balance`, `rejected_placement`, `watchdog`. A repeated valid strategy with different observations is not a flag. The client supplies the flags and displays the server's review decision. It does not decide that a packet is corrupt.

Receipt JSON: `game_id`, `sha256`, `stored`, `duplicate`, `review_state` (`accepted`, `additional_review`, `held`, `rejected`, or `pending`), `training` (`queued` only when accepted and not a duplicate, otherwise `not_promised`), `reason`, `review_towers`, `additional_review_remaining`. `stored: true` means the bytes are durable. It does not mean the trainer may start the next game. The trainer waits until `review_state` is `accepted` or `rejected`. `additional_review` means reread the listed towers and POST `/games/{id}/reread`. A lost receipt is recovered with GET `/games/{id}/status`.

Same game id and same bytes on a retry: `duplicate: true`, still one stored game, training not queued again. Same game id and different bytes: 409 `{error: "conflict", game_id, existing_sha256, got_sha256}`. The client stops retrying that packet. Header hash different from the body: 422 `{error: "hash mismatch", game_id}`. The client stops retrying until someone fixes it.

Retries: timeouts and 5xx use jittered backoff capped at 30 seconds, up to 6 attempts. 429 waits for `Retry-After`. 401 and 403 stop until credentials are fixed. Pending zips stay on disk after a crash or a lost reply.

## Commands

Actions: `stop`, `resume`, `skip_round`, `kill`, `clear_kill`, `sync`, `exploration`, `screenshot`. Anything else is rejected.

- `stop` cancels a queued click, releases keys, and pauses automation. The game itself may keep running.
- `resume` rechecks focus, map, and calibration. It is rejected while a kill latch is set or alignment fails.
- `skip_round` presses start-round once through the normal action-0 path, and only when the game state is idle. It does not fast-forward, skip a wave, or toggle speed. An uncertain screen reports no action.
- `kill` releases inputs, cancels pending work, and writes `runs/_distributed/kill.latch`. The latch survives reconnects and restarts. The interrupted game is preserved and uploaded as `abort`, not `defeat`. Resume, stop, and sync do not clear it.
- `clear_kill` is accepted from the server or from this PC. It persists the pause, then removes the latch. Automation stays paused until Resume. The same session, device, expiry, and duplicate checks apply as for the other remote actions.
- `sync` runs a full inventory exchange. During a game the new model is staged and activated at the next game. Local history is not cleared.
- `exploration` takes `params.percent`, a finite number from 0 to 100 inclusive. It applies at the next decision and is recorded on the action sequence.
- `screenshot` captures the current screen immediately and uploads it. It does not click, pause, or wait for the round to end. Acknowledge received, then applied or failed.

Duplicates of the same action id are ignored. An `expires_at` in the past is `timed_out`. A `device_id` for another PC is rejected.

`kill_reachable` on the heartbeat is true only while this process is connected. A remote kill cannot reach an offline PC. Treat a heartbeat older than about 15 seconds as offline and do not assume a kill sent in that gap was applied. The local window shows that limitation and the last heartbeat time.

## Sync order the client uses

1. POST inventory for every map, including pending games that belong to a map the operator has since left.
2. Upload anything the server lists, except model weights.
3. Mark `already_stored` rows as stored when the hash matches, or conflict when it does not.
4. GET geometry (fingerprint may be empty).
5. Recompute the fingerprint from that geometry.
6. GET model and knowledge only when their fingerprint equals the recomputed one and the map id matches.
7. Upload every pending journal, including other maps.

Offline with `allow_offline_cache` and a verified cache: play continues on that cache. No cache: the client waits. It never starts a connected game from a random or standalone brain.

## Full calibration and 64 slots

An unprovisioned map connects with `map_id` omitted. Heartbeat `calibration_assignments` or `GET /api/v1/calibrations/assignments` names the job. One local Scan aligns this screen from an actual game frame, then claims with `POST /api/v1/calibrations/{id}/claim` and `{prepared: true}`. Alignment is not a separate prerequisite. Heartbeat may include `calibration_job_id`, `calibration_phase`, and `calibration_detail` while idle. A real game keeps its own `game_id` and `map_id` and does not report an active calibration. The heartbeat reply `calibration_status` is the owned job, including submitted and terminal states. Submit sends terrain grids on the published lattice, a track centerline, and the prepared-wave record. The trainer may probe a coarser 1.5x lattice and expand those samples before submit. Track capture waits 20 seconds after start, then uses 10 screenshots. The trainer does not submit slot coordinates. After approval, runtime actions use `spec.slots` in id order. A 64-slot brain has 1934 outputs and the same 392 inputs.

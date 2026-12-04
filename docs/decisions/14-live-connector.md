# 14: Live connector for external markets

## Why

The tournament runs entries head to head on the organisers' engine, and the brief does not say
how an external market will be connected. The agent must therefore be easy to plug into any
engine without touching the simulator, the agent or the results.

## Design

`mm.live` is purely additive: no existing module, default or `make run` output changes.

| Choice | What it means |
|--------|---------------|
| Same agent, same gate | `LiveAgent` builds an `Observation`, calls `agent.quote` and passes the result through `apply_gate`, exactly like `mm.simulation`. The step counter, the reported `posted_bid`/`posted_ask` and the carried-over last trade price follow the simulator's loop. |
| Units at the edge only | Prices become ticks with `[instrument] tick_size`; sizes become lots with `[live] lot_size` (new file `config/live.toml`, so `default.toml` and its strict loader are untouched). Risk limits come from `[risk]`. |
| Three entry points | Python (`make_live_agent`, `on_update`, `on_message`), JSON lines on stdin/stdout (`python -m mm.live`, `make live`) and a stdlib HTTP server (`--http PORT`, `make live-http`). All share one `LiveAgent`. |
| Strict input | Unknown keys and wrong types are rejected with an error line naming the problem, and the bad message changes no state, so a typo cannot silently zero the position and one bad line cannot end a game. |
| Position is the venue's | The connector trusts the reported position rather than rebuilding it from fills, so the gate always limits against the venue's own number. |
| Other makers' prices optional | `best_bid`/`best_ask` feed the gate's existing `cross_book` rule, so quotes stay post-only when the venue reports them. |

## Evidence

`tests/test_live.py` replays full simulated episodes (several scenarios and agents, held-out
seeds) through the JSON path and checks every quote matches the simulator's to the tick, with
lot sizes and tick sizes changed only at the edge. It also covers the gate limits, reset, error
handling, the CLI and the HTTP server.

## Limits

v5's parameters were tuned in this simulator, in ticks and lots per step. In a market with a
different tick, volatility, flow or update cadence the agent still respects every limit, but its
edge is not guaranteed (see `docs/connecting.md`).

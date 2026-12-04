# Connecting the agent to your market

The agent was built and evaluated inside this repo's simulator, but nothing in the agent depends
on the simulator. Each step it receives one `Observation` (its position, its own fills, the public
trades, the last trade price, what it quoted last time) and returns one `Quote` (a bid and an ask,
each a price and a size). `mm.live` lets any external market or tournament engine supply those
observations and receive those quotes, with the same risk gate in between that every simulated
order passes through.

Nothing about the simulator changes: `make run` and every result in `docs/results/` are produced
exactly as before. `mm.live` only adds a new way to drive the same agent.

## How it works

```
your market / tournament engine
        | one update per interval: position, own fills, public trades, last trade price
        v
   mm.live.LiveAgent
        | prices -> integer ticks ([instrument] tick_size), sizes -> lots ([live] lot_size)
        v
   agent.quote(observation)      the agent in [agent] type, v5 `final` by default
        v
   apply_gate(...)               position limit, size, price band, no self-cross, no crossing
        |                        other makers' best prices ([risk] in config/default.toml)
        v
 quote back: bid price/size, ask price/size (null price = no order on that side)
```

Each call is one step of the simulator's loop (`mm.simulation.run_episode`): the step counter
starts at 0, the quote returned last time is reported back to the agent as its resting quote, and
the last trade price carries over when there were no trades. A test replays full simulated
episodes through `mm.live` and checks that every quote matches the simulator's to the tick
(`tests/test_live.py`).

Your side of the loop, once per interval:

1. Send an update with your current position, your fills and the public trades since the last
   update.
2. Cancel your resting orders and place the returned bid and ask (skip a side whose price is
   `null`).

## Three ways to connect

### 1. Python (recommended when the tournament gives you a Python hook)

```python
from mm.live import MarketUpdate, LiveFill, LiveTrade, make_live_agent
from mm.types import Side

agent = make_live_agent()                      # config/default.toml + config/live.toml

def on_tick(market):                           # called by your engine once per interval
    quote = agent.on_update(MarketUpdate(
        position=market.position,
        own_fills=tuple(LiveFill(Side(f.side), f.price, f.size) for f in market.my_fills),
        trades=tuple(LiveTrade(t.price, t.size) for t in market.trades),
        last_trade_price=market.last_price,
    ))
    market.cancel_all()
    if quote.bid_price is not None:
        market.buy_limit(quote.bid_price, quote.bid_size)
    if quote.ask_price is not None:
        market.sell_limit(quote.ask_price, quote.ask_size)
```

`market` stands for whatever object your engine provides. If you already have JSON-shaped
dicts, `agent.on_message(dict) -> dict` takes and returns the JSON format below directly.

Overrides for a venue with different rules, without editing any file:

```python
agent = make_live_agent(tick_size=0.05, lot_size=100, position_limit=20, max_order_size=5)
```

All arguments: `config_path`, `live_config_path`, `agent_type`, `tick_size`, `lot_size`,
`position_limit`, `max_order_size`, `max_quote_distance` (ticks). Call `agent.reset()` (or send
`"reset": true`) at the start of each new game.

### 2. JSON lines on stdin/stdout (any language)

```bash
PYTHONPATH=src python -m mm.live                       # local
docker run -i --rm mm-agent python -m mm.live          # Docker, after make build
make live                                              # the same as the Docker line
```

Write one JSON object per line to its stdin; it writes one JSON object per line to stdout, in
the same order, and flushes after each one. A startup line with the settings in use goes to
stderr, so stdout carries only quotes. The same flags as the Python overrides are available:
`--agent`, `--tick-size`, `--lot-size`, `--position-limit`, `--max-order-size`,
`--max-quote-distance`, `--config`, `--live-config`.

### 3. HTTP (when the engine calls a URL)

```bash
PYTHONPATH=src python -m mm.live --http 8000                                   # local
docker run --rm -p 8000:8000 mm-agent python -m mm.live --http 8000 --host 0.0.0.0
make live-http                                                                 # the same
```

| Method and path | Body | Reply |
|-----------------|------|-------|
| `POST /quote` | one update (JSON) | 200 with the quote, or 400 with `{"error": ...}` |
| `POST /reset` | anything | 200 `{"ok": true}` |
| `GET /health` | none | 200 `{"ok": true, "agent": ..., "tick_size": ..., "step": ...}` |

Standard library only, one request at a time in arrival order.

## Message format

### Update (you send)

| Key | Type | Required | Meaning |
|-----|------|----------|---------|
| `position` | number | yes | Your signed position in venue units (buys minus sells) |
| `cash` | number | no | Your cash. Informational: no agent uses it |
| `own_fills` | list | no | Your fills since the last update: `{"side": "buy" or "sell", "price": p, "size": s}`, side from your point of view |
| `trades` | list | no | Every public trade since the last update, yours included, oldest first: `{"price": p, "size": s}` |
| `last_trade_price` | number or null | no | The latest trade price. **Required on the first update of a game** (send the current price, the mid if there has been no trade; a first update with neither this nor any `trades` gets an error and changes nothing): the agent starts its fair value there. Afterwards, when omitted, the last of `trades` is used, else the previous value |
| `best_bid`, `best_ask` | number or null | no | Best prices resting from other participants, not yours. When given, a side that would cross them is dropped, so the agent never takes liquidity |
| `reset` | bool | no | `true` starts a new game: fresh agent state, step 0 |

Unknown keys are rejected (so a typo such as `postion` is not silently ignored).

### Quote (you receive)

| Key | Meaning |
|-----|---------|
| `step` | 0, 1, 2, ... since the start or the last reset |
| `bid_price`, `ask_price` | Limit prices to place, on the tick grid; `null` means no order on that side |
| `bid_size`, `ask_size` | Sizes in venue units (lots x `lot_size`); 0 when that side has no order |
| `fair_value` | The agent's own estimate of the value, for logging |
| `bid_ticks`, `ask_ticks` | The same prices as integer ticks |
| `gate_events` | Every side the risk gate rejected or clipped: `{"side", "rule", "detail"}` |

An input line that cannot be used gets `{"error": "..."}` instead, and changes no state (the
step does not advance), so one bad message never knocks the agent out of a game.

### Example session

Real output of `python -m mm.live` with the default config (tick 0.01, lot 1, position limit 50):

```
> {"position": 0, "last_trade_price": 100.00}
< {"step": 0, "bid_price": 99.95, "bid_size": 8, "ask_price": 100.05, "ask_size": 8, "fair_value": 100.0, "bid_ticks": 9995, "ask_ticks": 10005, "gate_events": []}
> {"position": 8, "own_fills": [{"side": "buy", "price": 99.95, "size": 8}], "trades": [{"price": 99.95, "size": 8}]}
< {"step": 1, "bid_price": 99.92, "bid_size": 8, "ask_price": 100.02, "ask_size": 8, "fair_value": 99.986475, "bid_ticks": 9992, "ask_ticks": 10002, "gate_events": []}
> {"position": 50}
< {"step": 2, "bid_price": null, "bid_size": 0, "ask_price": 99.93, "ask_size": 8, "fair_value": 99.983572, "bid_ticks": null, "ask_ticks": 9993, "gate_events": [{"side": "buy", "rule": "position_clip", "detail": "size 8 clipped to 0"}]}
> {"position": 0, "postion": 3}
< {"error": "unknown key(s) postion; known: best_ask, best_bid, cash, last_trade_price, own_fills, position, reset, trades"}
```

After being filled on the bid, the agent lowers its fair value and skews both quotes down to
shed inventory. At the position limit the gate removes the bid, so it can only sell.

## Settings

| Setting | Where | Default |
|---------|-------|---------|
| Agent | `[agent] type` in `config/default.toml`, or `--agent` / `agent_type` | `final` (v5) |
| Tick size | `[instrument] tick_size`, or `--tick-size` | 0.01 |
| Lot size (venue units per lot) | `[live] lot_size` in `config/live.toml`, or `--lot-size` | 1 |
| Position limit, lots | `[risk] position_limit`, or `--position-limit` | 50 |
| Max order size, lots | `[risk] max_order_size`, or `--max-order-size` | 10 |
| Price band, ticks from last trade | `[risk] max_quote_distance`, or `--max-quote-distance` | 50 |

Prices are rounded to the nearest tick and sizes to the nearest lot. Set `lot_size` to the venue's
minimum order size and `tick_size` to its tick, so the conversions are exact. Set the position
limit to the tournament's limit (or lower): the gate guarantees that even a complete fill of both
quotes keeps the position within it.

## What to expect (honest limits)

- **The agent's parameters were fitted to this simulator.** v5's spread, skew and filter
  constants (`[agent.final]`, `[agent.kalman]`) were tuned on simulated dev seeds and work in
  ticks and lots. They assume roughly one taker per step, a volatility of about 1 tick per step
  and the simulator's fill-rate decay. In a market with a very different tick, volatility or
  flow, the agent still quotes safely (the gate enforces every limit) but its edge is not
  guaranteed. If the venue's price moves many ticks per update, set a coarser `tick_size` so one
  agent tick is closer to one simulated tick.
- **One update = one step.** The agent's estimates assume a fixed interval between updates. Call
  it at a steady cadence (for example every tick of the tournament clock), not on every book
  change.
- **Position is taken from you.** The connector trusts the `position` you send; it does not
  rebuild it from fills. Send the venue's own number.
- **Head to head.** In the simulator's competing-maker scenarios v5 wins on Sharpe but earns less
  PnL than a tighter rival (`docs/results/competition/heldout.md`). `--agent` lets you pick another
  registered agent (`skew`, `kalman_tuned`, `competitive`, ...) without code changes.

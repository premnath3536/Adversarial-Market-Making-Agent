"""Connect the agent to an external market: one market update in, one gated quote out.

The simulator drives an agent step by step: it builds an `Observation`, calls `agent.quote`,
passes the quote through the risk gate (`apply_gate`) and posts what the gate accepts. This
module does the same for a market we do not own (for example a tournament engine), so the
agent and the gate run unchanged and only the units differ:

    external update (prices, sizes, cash)          LiveAgent                 quote out
    ------------------------------------  ->  ticks and lots  ->  agent  ->  gate  ->  prices, sizes

- Prices become integer ticks with `[instrument] tick_size` (rounded to the nearest tick).
- Sizes become whole lots with `[live] lot_size` from `config/live.toml` (rounded).
- Position limit, maximum order size and price band come from `[risk]` in the main config.
- The agent is the one named by `[agent] type` (v5 `final` by default).

Three ways to use it, all on the same `LiveAgent`:

1. Python:   `make_live_agent().on_update(MarketUpdate(position=0, last_trade_price=100.0))`
2. CLI:      `python -m mm.live` reads one JSON update per line on stdin and writes one JSON
             quote per line on stdout (`docker run -i --rm mm-agent python -m mm.live`).
3. HTTP:     `python -m mm.live --http 8000` serves POST /quote, POST /reset and GET /health.

The message format is documented in `docs/connecting.md`.
"""

import argparse
import json
import sys
import threading
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TextIO

from mm.agent import AGENT_NAMES, Agent, Observation, OwnFill, Quote, Trade, make_agent
from mm.config import DEFAULT_CONFIG_PATH, ConfigError, SimConfig, load_config
from mm.engine.units import price_to_ticks, ticks_to_price
from mm.risk import GateEvent, apply_gate
from mm.types import Side

DEFAULT_LIVE_CONFIG_PATH = DEFAULT_CONFIG_PATH.parent / "live.toml"

# Keys accepted in a JSON market update; anything else is rejected so a typo is not ignored.
UPDATE_KEYS = frozenset(
    {"position", "cash", "own_fills", "trades", "last_trade_price", "best_bid", "best_ask", "reset"}
)
FILL_KEYS = frozenset({"side", "price", "size"})
TRADE_KEYS = frozenset({"price", "size"})


class UpdateError(ValueError):
    """A market update that cannot be used: wrong key, type or value. No state was changed."""


@dataclass(frozen=True)
class LiveSettings:
    """`[live]` in config/live.toml: what the simulator has no notion of."""

    lot_size: float  # venue quantity per agent lot; every size is converted with it

    def __post_init__(self) -> None:
        if not self.lot_size > 0:
            raise ValueError("live lot_size must be > 0")


@dataclass(frozen=True)
class LiveFill:
    """One of our own fills since the previous update, in venue units. `side` is ours."""

    side: Side
    price: float
    size: float


@dataclass(frozen=True)
class LiveTrade:
    """One public trade since the previous update (ours included), in venue units."""

    price: float
    size: float


@dataclass(frozen=True)
class MarketUpdate:
    """Everything the agent needs from the market for one quote, in venue units.

    position          our signed position (buys minus sells)
    cash              our cash; informational, no agent uses it
    own_fills         our fills since the previous update
    trades            every public trade since the previous update, ours included, in time order
    last_trade_price  the latest trade price; send the current price (e.g. the mid) on the
                      first update. When None, the last of `trades` is used, else the previous
                      value, else `[instrument] initial_price`
    best_bid/best_ask the best prices resting from other participants (not ours); when given,
                      the gate drops a side that would cross them (resting orders are post-only)
    reset             start a new game: fresh agent state before this update is used
    """

    position: float
    cash: float = 0.0
    own_fills: tuple[LiveFill, ...] = ()
    trades: tuple[LiveTrade, ...] = ()
    last_trade_price: float | None = None
    best_bid: float | None = None
    best_ask: float | None = None
    reset: bool = False

    @classmethod
    def from_dict(cls, message: Mapping[str, Any]) -> "MarketUpdate":
        """Parse a JSON message (see docs/connecting.md). Raises ValueError naming the problem."""
        unknown = sorted(set(message) - UPDATE_KEYS)
        if unknown:
            raise UpdateError(f"unknown key(s) {', '.join(unknown)}; known: {_names(UPDATE_KEYS)}")
        if "position" not in message:
            raise UpdateError("missing required key 'position'")
        reset = message.get("reset", False)
        if not isinstance(reset, bool):
            raise UpdateError("'reset' must be true or false")
        return cls(
            position=_number(message["position"], "position"),
            cash=_number(message.get("cash", 0.0), "cash"),
            own_fills=tuple(
                _fill(item, f"own_fills[{i}]")
                for i, item in enumerate(_list(message.get("own_fills", []), "own_fills"))
            ),
            trades=tuple(
                _trade(item, f"trades[{i}]")
                for i, item in enumerate(_list(message.get("trades", []), "trades"))
            ),
            last_trade_price=_optional_price(message.get("last_trade_price"), "last_trade_price"),
            best_bid=_optional_price(message.get("best_bid"), "best_bid"),
            best_ask=_optional_price(message.get("best_ask"), "best_ask"),
            reset=reset,
        )


@dataclass(frozen=True)
class LiveQuote:
    """The gated quote to place, in venue units. A None price means no order on that side.

    `bid_ticks`/`ask_ticks` are the same prices in integer ticks; `fair_value` is the agent's
    own estimate of the value (price units, for logging); `gate_events` lists every side the
    gate rejected or clipped this step.
    """

    step: int
    bid_price: float | None
    bid_size: float
    ask_price: float | None
    ask_size: float
    fair_value: float
    bid_ticks: int | None
    ask_ticks: int | None
    gate_events: tuple[GateEvent, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "bid_price": self.bid_price,
            "bid_size": self.bid_size,
            "ask_price": self.ask_price,
            "ask_size": self.ask_size,
            "fair_value": self.fair_value,
            "bid_ticks": self.bid_ticks,
            "ask_ticks": self.ask_ticks,
            "gate_events": [
                {"side": e.side.value, "rule": e.rule, "detail": e.detail} for e in self.gate_events
            ],
        }


class LiveAgent:
    """Runs one agent and the risk gate against an external market, one update at a time.

    It mirrors the simulator's step loop (mm.simulation): the step counter starts at 0, the
    previous step's gated quote is reported back to the agent as `posted_bid`/`posted_ask`,
    and the last trade price carries over when a step has no trades.
    """

    def __init__(
        self,
        config: SimConfig,
        settings: LiveSettings,
        agent_factory: Callable[[], Agent] | None = None,
    ) -> None:
        self.config = config
        self.settings = settings
        self._factory = agent_factory or (lambda: make_agent(config))
        self._decimals = _decimals(config.instrument.tick_size)
        self.reset()

    @property
    def step(self) -> int:
        """The step number the next update will get."""
        return self._step

    @property
    def tick_size(self) -> float:
        return self.config.instrument.tick_size

    @property
    def lot_size(self) -> float:
        return self.settings.lot_size

    def reset(self) -> None:
        """Start a new game: a fresh agent, step 0, nothing posted."""
        self.agent = self._factory()
        self._step = 0
        self._posted: Quote | None = None
        self._last_trade_ticks = self.config.instrument.initial_price_ticks

    def on_update(self, update: MarketUpdate) -> LiveQuote:
        """Turn one market update into the gated quote to place for the next interval.

        The first update of a game (the first ever, or one with `reset`) must carry a price,
        either `last_trade_price` or at least one trade: the agent starts its fair value there,
        and guessing `[instrument] initial_price` could quote far from the real market. A
        rejected update changes no state.
        """
        if (update.reset or self._step == 0) and (
            update.last_trade_price is None and not update.trades
        ):
            raise UpdateError(
                "the first update of a game needs 'last_trade_price' (the current price, "
                "e.g. the mid) or at least one trade"
            )
        if update.reset:
            self.reset()
        if update.last_trade_price is not None:
            self._last_trade_ticks = self._ticks(update.last_trade_price)
        elif update.trades:
            self._last_trade_ticks = self._ticks(update.trades[-1].price)

        position = self._lots(update.position)
        posted = self._posted
        obs = Observation(
            step=self._step,
            position=position,
            cash=round(update.cash / (self.tick_size * self.lot_size)),
            own_fills=tuple(
                OwnFill(f.side, self._ticks(f.price), self._lots(f.size)) for f in update.own_fills
            ),
            last_step_trades=tuple(
                Trade(self._ticks(t.price), self._lots(t.size)) for t in update.trades
            ),
            last_trade_price=self._last_trade_ticks,
            posted_bid=posted.bid_price if posted is not None else None,
            posted_ask=posted.ask_price if posted is not None else None,
        )
        gated = apply_gate(
            self.agent.quote(obs),
            position,
            self._last_trade_ticks,
            self.config.risk,
            book_bid=self._optional_ticks(update.best_bid),
            book_ask=self._optional_ticks(update.best_ask),
        )
        quote = gated.quote
        self._posted = quote
        step = self._step
        self._step += 1
        return LiveQuote(
            step=step,
            bid_price=self._price(quote.bid_price),
            bid_size=self._size(quote.bid_size),
            ask_price=self._price(quote.ask_price),
            ask_size=self._size(quote.ask_size),
            fair_value=round(quote.fair_value * self.tick_size, self._decimals + 4),
            bid_ticks=quote.bid_price,
            ask_ticks=quote.ask_price,
            gate_events=tuple(gated.events),
        )

    def on_message(self, message: Mapping[str, Any]) -> dict[str, Any]:
        """JSON in, JSON out: parse an update, quote, and return the quote as a dict."""
        return self.on_update(MarketUpdate.from_dict(message)).to_dict()

    def describe(self) -> dict[str, Any]:
        """The settings in force, for a startup line or GET /health."""
        risk = self.config.risk
        return {
            "agent": self.config.agent.type,
            "tick_size": self.tick_size,
            "lot_size": self.lot_size,
            "position_limit": risk.position_limit,
            "max_order_size": risk.max_order_size,
            "max_quote_distance": risk.max_quote_distance,
            "step": self._step,
        }

    def _ticks(self, price: float) -> int:
        return price_to_ticks(price, self.tick_size)

    def _optional_ticks(self, price: float | None) -> int | None:
        return None if price is None else self._ticks(price)

    def _lots(self, size: float) -> int:
        return round(size / self.lot_size)

    def _price(self, ticks: int | None) -> float | None:
        if ticks is None:
            return None
        return round(ticks_to_price(ticks, self.tick_size), self._decimals)

    def _size(self, lots: int) -> float:
        value = round(lots * self.lot_size, 10)
        return int(value) if value.is_integer() else value


def load_live_settings(path: Path | None = None) -> LiveSettings:
    """Read `[live]` from config/live.toml (or `path`). Unknown keys are rejected."""
    with (path or DEFAULT_LIVE_CONFIG_PATH).open("rb") as handle:
        raw = tomllib.load(handle)
    table = raw.get("live")
    if not isinstance(table, dict) or set(raw) != {"live"}:
        raise ConfigError("the live config must hold exactly one table, [live]")
    unknown = sorted(set(table) - {"lot_size"})
    if unknown:
        raise ConfigError(f"unknown key(s) in [live]: {', '.join(unknown)}")
    if "lot_size" not in table:
        raise ConfigError("missing key 'live.lot_size'")
    return LiveSettings(lot_size=_number(table["lot_size"], "live.lot_size"))


def make_live_agent(
    config_path: Path | None = None,
    live_config_path: Path | None = None,
    *,
    agent_type: str | None = None,
    tick_size: float | None = None,
    lot_size: float | None = None,
    position_limit: int | None = None,
    max_order_size: int | None = None,
    max_quote_distance: int | None = None,
) -> LiveAgent:
    """Build a LiveAgent from the config files, with optional overrides of single values.

    With no arguments: config/default.toml (base scenario) and config/live.toml, so the agent,
    its parameters and the risk limits are exactly those `make run` evaluates.
    """
    config = load_config(config_path)
    if agent_type is not None:
        if agent_type not in AGENT_NAMES:
            raise ConfigError(f"unknown agent type {agent_type!r}; known: {', '.join(AGENT_NAMES)}")
        config = replace(config, agent=replace(config.agent, type=agent_type))
    if tick_size is not None:
        config = replace(config, instrument=replace(config.instrument, tick_size=tick_size))
    risk_overrides = {
        "position_limit": position_limit,
        "max_order_size": max_order_size,
        "max_quote_distance": max_quote_distance,
    }
    for name, value in risk_overrides.items():
        if value is not None and value < 1:
            raise ConfigError(f"{name} must be >= 1")
    risk = replace(
        config.risk, **{name: value for name, value in risk_overrides.items() if value is not None}
    )
    config = replace(config, risk=risk)
    settings = load_live_settings(live_config_path)
    if lot_size is not None:
        settings = LiveSettings(lot_size=lot_size)
    return LiveAgent(config, settings)


def run_lines(live: LiveAgent, lines: TextIO, out: TextIO) -> int:
    """The JSON-lines protocol: one update per input line, one quote per output line.

    A line that cannot be used gets `{"error": "..."}` and changes no state; blank lines are
    skipped. Returns the number of error lines written.
    """
    errors = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            response = live.on_message(_parse_object(line))
        except ValueError as error:  # json.JSONDecodeError is a ValueError too
            response = {"error": str(error)}
            errors += 1
        out.write(json.dumps(response) + "\n")
        out.flush()
    return errors


def make_server(live: LiveAgent, host: str, port: int) -> ThreadingHTTPServer:
    """A small HTTP server (stdlib only) around `live`. Port 0 picks a free port.

    POST /quote   body: one update (JSON)  ->  200 with the quote, or 400 with {"error": ...}
    POST /reset   start a new game         ->  200 {"ok": true}
    GET  /health  settings and step        ->  200 {"ok": true, ...}
    Requests are handled one at a time, in arrival order.
    """
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/health":
                self._send(404, {"error": f"unknown path {self.path}"})
                return
            with lock:
                self._send(200, {"ok": True, **live.describe()})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length).decode("utf-8")
            with lock:
                if self.path == "/reset":
                    live.reset()
                    self._send(200, {"ok": True})
                elif self.path == "/quote":
                    try:
                        self._send(200, live.on_message(_parse_object(body)))
                    except ValueError as error:
                        self._send(400, {"error": str(error)})
                else:
                    self._send(404, {"error": f"unknown path {self.path}"})

        def log_message(self, format: str, *args: Any) -> None:
            return  # keep stderr quiet; the caller logs if it wants to

        def _send(self, status: int, payload: Mapping[str, Any]) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return ThreadingHTTPServer((host, port), Handler)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m mm.live",
        description="Quote in an external market: JSON updates in, JSON quotes out "
        "(stdin/stdout by default, or HTTP with --http). See docs/connecting.md.",
    )
    parser.add_argument("--config", type=Path, default=None, help="default: config/default.toml")
    parser.add_argument("--live-config", type=Path, default=None, help="default: config/live.toml")
    parser.add_argument("--agent", choices=AGENT_NAMES, help="default: [agent] type (final)")
    parser.add_argument("--tick-size", type=float, help="default: [instrument] tick_size")
    parser.add_argument("--lot-size", type=float, help="default: [live] lot_size")
    parser.add_argument("--position-limit", type=int, help="default: [risk] position_limit")
    parser.add_argument("--max-order-size", type=int, help="default: [risk] max_order_size")
    parser.add_argument(
        "--max-quote-distance", type=int, help="default: [risk] max_quote_distance (ticks)"
    )
    parser.add_argument("--http", type=int, metavar="PORT", help="serve HTTP instead of stdin")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind address")
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None, stdin: TextIO | None = None, stdout: TextIO | None = None
) -> int:
    args = parse_args(argv)
    live = make_live_agent(
        args.config,
        args.live_config,
        agent_type=args.agent,
        tick_size=args.tick_size,
        lot_size=args.lot_size,
        position_limit=args.position_limit,
        max_order_size=args.max_order_size,
        max_quote_distance=args.max_quote_distance,
    )
    settings = json.dumps(live.describe())
    if args.http is not None:
        server = make_server(live, args.host, args.http)
        host, port = server.server_address[:2]
        print(f"mm.live: {settings}; serving http://{host!s}:{port}", file=sys.stderr, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    print(f"mm.live: {settings}; reading JSON lines on stdin", file=sys.stderr, flush=True)
    run_lines(live, stdin or sys.stdin, stdout or sys.stdout)
    return 0


def _parse_object(text: str) -> dict[str, Any]:
    message = json.loads(text)
    if not isinstance(message, dict):
        raise UpdateError("each update must be a JSON object")
    return message


def _names(keys: frozenset[str]) -> str:
    return ", ".join(sorted(keys))


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise UpdateError(f"'{name}' must be a number, got {value!r}")
    return float(value)


def _optional_price(value: Any, name: str) -> float | None:
    if value is None:
        return None
    price = _number(value, name)
    if price <= 0:
        raise UpdateError(f"'{name}' must be > 0, got {value!r}")
    return price


def _size_value(value: Any, name: str) -> float:
    size = _number(value, name)
    if size <= 0:
        raise UpdateError(f"'{name}' must be > 0, got {value!r}")
    return size


def _list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise UpdateError(f"'{name}' must be a list")
    return value


def _object(value: Any, name: str, keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise UpdateError(f"'{name}' must be an object")
    if set(value) != keys:
        raise UpdateError(f"'{name}' must have exactly the keys {_names(keys)}")
    return value


def _fill(value: Any, name: str) -> LiveFill:
    item = _object(value, name, FILL_KEYS)
    side = item["side"]
    if side not in ("buy", "sell"):
        raise UpdateError(f'\'{name}.side\' must be "buy" or "sell", got {side!r}')
    return LiveFill(
        side=Side(side),
        price=_size_value(item["price"], f"{name}.price"),
        size=_size_value(item["size"], f"{name}.size"),
    )


def _trade(value: Any, name: str) -> LiveTrade:
    item = _object(value, name, TRADE_KEYS)
    return LiveTrade(
        price=_size_value(item["price"], f"{name}.price"),
        size=_size_value(item["size"], f"{name}.size"),
    )


def _decimals(tick_size: float) -> int:
    """Decimal places of the tick size (0.01 -> 2, 0.25 -> 2, 5 -> 0), to print clean prices."""
    exponent = Decimal(str(tick_size)).normalize().as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


if __name__ == "__main__":
    sys.exit(main())

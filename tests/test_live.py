"""The live connector (mm.live): same quotes as the simulator, JSON in and out, CLI and HTTP."""

import io
import json
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mm.agent import Agent, Observation, Quote, make_agent
from mm.config import ConfigError, SimConfig, load_config
from mm.live import (
    LiveAgent,
    LiveSettings,
    MarketUpdate,
    UpdateError,
    load_live_settings,
    main,
    make_live_agent,
    make_server,
    run_lines,
)
from mm.simulation import run_episode

STEPS = 300


class Recorder:
    """Wraps an agent and keeps every observation it was given."""

    def __init__(self, inner: Agent) -> None:
        self.inner = inner
        self.observations: list[Observation] = []

    def quote(self, obs: Observation) -> Quote:
        self.observations.append(obs)
        return self.inner.quote(obs)


def sim_config(scenario: str = "base", seed: int = 1000, agent: str | None = None) -> SimConfig:
    config = replace(load_config(scenario=scenario), n_steps=STEPS, seed=seed)
    if agent is not None:
        config = replace(config, agent=replace(config.agent, type=agent))
    return config


def update_from(obs: Observation, tick_size: float, lot_size: float) -> dict[str, Any]:
    """What a venue would send for this observation, in prices and venue sizes."""
    return {
        "position": obs.position * lot_size,
        "cash": obs.cash * tick_size * lot_size,
        "own_fills": [
            {"side": f.side.value, "price": f.price * tick_size, "size": f.size * lot_size}
            for f in obs.own_fills
        ],
        "trades": [
            {"price": t.price * tick_size, "size": t.size * lot_size} for t in obs.last_step_trades
        ],
        "last_trade_price": obs.last_trade_price * tick_size,
    }


def replay(config: SimConfig, lot_size: float = 1.0, explicit_last_trade: bool = True):
    """Run the simulator, then feed its observations through a LiveAgent as JSON text."""
    recorder = Recorder(make_agent(config))
    result = run_episode(config, agent=recorder)
    live = LiveAgent(config, LiveSettings(lot_size=lot_size))
    quotes = []
    for obs in recorder.observations:
        message = update_from(obs, config.instrument.tick_size, lot_size)
        if not explicit_last_trade and obs.step > 0:
            del message["last_trade_price"]  # must be derived from trades or carried over
        quotes.append(json.loads(json.dumps(live.on_message(json.loads(json.dumps(message))))))
    return result, quotes


@pytest.mark.parametrize(
    ("scenario", "seed", "agent"),
    [
        ("base", 1000, None),
        ("toxic", 1001, None),
        ("bursty_takers", 1002, None),
        ("realistic_mix", 1003, None),
        ("base", 1004, "skew"),
        ("base", 1005, "competitive"),
    ],
)
def test_live_quotes_match_the_simulator_step_for_step(scenario, seed, agent):
    config = sim_config(scenario, seed, agent)
    result, quotes = replay(config)
    assert len(quotes) == len(result.steps) == STEPS
    for step, quote in zip(result.steps, quotes, strict=True):
        assert quote["step"] == step.step
        assert quote["bid_ticks"] == step.bid_price
        assert quote["ask_ticks"] == step.ask_price
        assert quote["bid_size"] == step.bid_size
        assert quote["ask_size"] == step.ask_size
        assert quote["fair_value"] == pytest.approx(step.fair_value * 0.01, abs=1e-6)


def test_live_quotes_match_without_an_explicit_last_trade_price():
    config = sim_config("base", 1006)
    result, quotes = replay(config, explicit_last_trade=False)
    assert [q["bid_ticks"] for q in quotes] == [s.bid_price for s in result.steps]
    assert [q["ask_ticks"] for q in quotes] == [s.ask_price for s in result.steps]


def test_lot_size_scales_sizes_in_and_out_without_changing_quotes():
    config = sim_config("base", 1007)
    result, quotes = replay(config, lot_size=100.0)
    assert [q["bid_ticks"] for q in quotes] == [s.bid_price for s in result.steps]
    assert [q["bid_size"] for q in quotes] == [s.bid_size * 100 for s in result.steps]
    assert [q["ask_size"] for q in quotes] == [s.ask_size * 100 for s in result.steps]


def test_a_coarser_tick_size_only_changes_the_price_units():
    config = sim_config("base", 1008)
    coarse = replace(config, instrument=replace(config.instrument, tick_size=0.5))
    recorder = Recorder(make_agent(config))
    result = run_episode(config, agent=recorder)
    live = LiveAgent(coarse, LiveSettings(lot_size=1.0))
    for obs, step in zip(recorder.observations, result.steps, strict=True):
        quote = live.on_message(update_from(obs, 0.5, 1.0))
        assert quote["bid_ticks"] == step.bid_price
        assert quote["bid_price"] == (None if step.bid_price is None else step.bid_price * 0.5)


def test_output_is_plain_json_with_the_documented_keys():
    live = make_live_agent()
    out = live.on_message({"position": 0, "last_trade_price": 100.0})
    assert json.loads(json.dumps(out)) == out
    assert set(out) == {
        "step",
        "bid_price",
        "bid_size",
        "ask_price",
        "ask_size",
        "fair_value",
        "bid_ticks",
        "ask_ticks",
        "gate_events",
    }
    assert out["step"] == 0
    assert out["bid_price"] < 100.0 < out["ask_price"]
    assert out["bid_ticks"] == round(out["bid_price"] / 0.01)
    assert out["gate_events"] == []


def test_prices_are_printed_on_the_tick_grid_without_float_noise():
    live = make_live_agent()
    out = live.on_message({"position": 0, "last_trade_price": 99.97})
    assert repr(out["bid_price"]) == repr(round(out["bid_price"], 2))
    assert repr(out["ask_price"]) == repr(round(out["ask_price"], 2))


def test_gate_clips_at_the_position_limit():
    live = make_live_agent()
    out = live.on_message({"position": 50, "last_trade_price": 100.0})
    assert out["bid_price"] is None and out["bid_size"] == 0
    assert out["ask_price"] is not None
    assert {(e["side"], e["rule"]) for e in out["gate_events"]} == {("buy", "position_clip")}


def test_gate_clips_size_to_the_remaining_capacity():
    live = make_live_agent()
    out = live.on_message({"position": 47, "last_trade_price": 100.0})
    assert out["bid_size"] == 3


def test_position_limit_override_is_enforced():
    live = make_live_agent(position_limit=2)
    out = live.on_message({"position": 0, "last_trade_price": 100.0})
    assert out["bid_size"] == 2 and out["ask_size"] == 2


def test_quote_never_crosses_other_makers_best_prices():
    live = make_live_agent()
    out = live.on_message(
        {"position": 0, "last_trade_price": 100.0, "best_bid": 100.10, "best_ask": 99.90}
    )
    assert out["bid_price"] is None and out["ask_price"] is None
    assert {e["rule"] for e in out["gate_events"]} == {"cross_book"}


def test_reset_starts_a_new_game():
    live = make_live_agent()
    first = live.on_message({"position": 0, "last_trade_price": 100.0})
    live.on_message(
        {
            "position": 5,
            "own_fills": [{"side": "buy", "price": 99.95, "size": 5}],
            "trades": [{"price": 99.95, "size": 5}],
        }
    )
    again = live.on_message({"position": 0, "last_trade_price": 100.0, "reset": True})
    assert again == first
    live.reset()
    assert live.step == 0


def test_last_trade_price_carries_over_when_a_step_has_no_trades():
    live = make_live_agent()
    live.on_message({"position": 0, "last_trade_price": 120.0})
    out = live.on_message({"position": 0})
    # Quotes stay centred near 120, so the price band (50 ticks from the last trade) passes.
    assert out["gate_events"] == []
    assert 119.0 < out["bid_price"] < out["ask_price"] < 121.0


@pytest.mark.parametrize(
    ("message", "fragment"),
    [
        ({}, "missing required key 'position'"),
        ({"position": 0, "postion": 1}, "unknown key(s) postion"),
        ({"position": "1"}, "'position' must be a number"),
        ({"position": True}, "'position' must be a number"),
        ({"position": 0, "reset": 1}, "'reset' must be true or false"),
        ({"position": 0, "trades": {}}, "'trades' must be a list"),
        ({"position": 0, "trades": [5]}, "'trades[0]' must be an object"),
        ({"position": 0, "trades": [{"price": 1}]}, "'trades[0]' must have exactly the keys"),
        (
            {"position": 0, "own_fills": [{"side": "long", "price": 1, "size": 1}]},
            "'own_fills[0].side' must be",
        ),
        ({"position": 0, "trades": [{"price": -1, "size": 1}]}, "'trades[0].price' must be > 0"),
        ({"position": 0, "last_trade_price": 0}, "'last_trade_price' must be > 0"),
    ],
)
def test_bad_updates_are_rejected_with_a_clear_message(message, fragment):
    with pytest.raises(UpdateError, match=None) as error:
        MarketUpdate.from_dict(message)
    assert fragment in str(error.value)


def test_json_lines_protocol_reports_errors_and_keeps_going():
    live = make_live_agent()
    lines = io.StringIO(
        '{"position": 0, "last_trade_price": 100.0}\n'
        "\n"
        "not json\n"
        "[1, 2]\n"
        '{"position": 0, "bogus": 1}\n'
        '{"position": 0}\n'
    )
    out = io.StringIO()
    errors = run_lines(live, lines, out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert errors == 3
    assert len(replies) == 5
    assert replies[0]["step"] == 0
    assert all("error" in reply for reply in replies[1:4])
    assert replies[4]["step"] == 1  # the bad lines did not advance the step


def test_cli_main_reads_stdin_and_writes_one_quote_per_line():
    stdin = io.StringIO('{"position": 0, "last_trade_price": 100.0}\n{"position": 0}\n')
    stdout = io.StringIO()
    assert main(["--agent", "skew", "--lot-size", "10"], stdin=stdin, stdout=stdout) == 0
    replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [r["step"] for r in replies] == [0, 1]
    assert replies[0]["bid_price"] == 99.98  # v1: 2-tick half-spread around the last trade
    assert replies[0]["bid_size"] == 50  # 5 lots x lot_size 10


def test_make_live_agent_uses_the_default_config_and_live_settings():
    live = make_live_agent()
    config = load_config()
    assert live.config == config
    assert live.lot_size == load_live_settings().lot_size
    assert live.describe()["agent"] == "final"


def test_make_live_agent_applies_overrides():
    live = make_live_agent(
        agent_type="kalman",
        tick_size=0.05,
        lot_size=2.0,
        position_limit=7,
        max_order_size=3,
        max_quote_distance=9,
    )
    described = live.describe()
    assert described["agent"] == "kalman"
    assert described["tick_size"] == 0.05
    assert described["lot_size"] == 2.0
    assert (live.config.risk.position_limit, live.config.risk.max_order_size) == (7, 3)
    assert live.config.risk.max_quote_distance == 9


def test_make_live_agent_rejects_bad_overrides():
    with pytest.raises(ConfigError, match="unknown agent type"):
        make_live_agent(agent_type="nope")
    with pytest.raises(ConfigError, match="position_limit must be >= 1"):
        make_live_agent(position_limit=0)
    with pytest.raises(ValueError, match="lot_size must be > 0"):
        make_live_agent(lot_size=0.0)


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("[live]\nlot_size = 1.0\nextra = 2\n", "unknown key(s) in [live]: extra"),
        ("[live]\n", "missing key 'live.lot_size'"),
        ("[other]\nlot_size = 1.0\n", "exactly one table, [live]"),
    ],
)
def test_live_settings_file_is_strict(tmp_path: Path, text, fragment):
    path = tmp_path / "live.toml"
    path.write_text(text)
    with pytest.raises(ConfigError) as error:
        load_live_settings(path)
    assert fragment in str(error.value)


def test_live_settings_file_is_read(tmp_path: Path):
    path = tmp_path / "live.toml"
    path.write_text("[live]\nlot_size = 0.001\n")
    assert load_live_settings(path).lot_size == 0.001
    assert make_live_agent(live_config_path=path).lot_size == 0.001


def _request(
    base: str, path: str, body: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        base + path, data=data, method="GET" if data is None else "POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_http_server_quotes_resets_and_reports_health():
    live = make_live_agent()
    server = make_server(live, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        status, first = _request(base, "/quote", {"position": 0, "last_trade_price": 100.0})
        assert status == 200 and first["step"] == 0
        assert first == make_live_agent().on_message({"position": 0, "last_trade_price": 100.0})
        status, health = _request(base, "/health")
        assert status == 200 and health["ok"] and health["step"] == 1
        assert _request(base, "/reset", {}) == (200, {"ok": True})
        status, again = _request(base, "/quote", {"position": 0, "last_trade_price": 100.0})
        assert again == first
        status, error = _request(base, "/quote", {"nope": 1})
        assert status == 400 and "unknown key(s) nope" in error["error"]
        assert _request(base, "/other", {})[0] == 404
        assert _request(base, "/other")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_first_update_without_a_price_is_rejected_and_changes_nothing():
    live = make_live_agent()
    with pytest.raises(UpdateError, match="first update of a game needs 'last_trade_price'"):
        live.on_message({"position": 0})
    assert live.step == 0
    out = live.on_message({"position": 0, "last_trade_price": 100.0})
    assert out["step"] == 0


def test_first_update_may_give_its_price_through_a_trade():
    live = make_live_agent()
    out = live.on_message({"position": 0, "trades": [{"price": 100.0, "size": 1}]})
    assert out["step"] == 0 and out["bid_ticks"] < 10000 < out["ask_ticks"]


def test_reset_without_a_price_is_rejected_and_keeps_the_game():
    live = make_live_agent()
    live.on_message({"position": 0, "last_trade_price": 100.0})
    live.on_message({"position": 0})
    with pytest.raises(UpdateError, match="first update of a game"):
        live.on_message({"position": 0, "reset": True})
    assert live.step == 2

"""PNG plots of the evaluation, drawn on matplotlib's Agg canvas (no pyplot global state).

- sharpe_by_scenario.png: mean Sharpe per scenario with its 95% CI.
- pnl_decomposition.png: spread capture, inventory PnL and final PnL per scenario.
- episode_anatomy.png: a window of one episode: true value, fair value, quotes, fills, inventory.
- markouts.png: markout per lot by horizon, informed vs noise, for a few scenarios.
"""

import math
from pathlib import Path
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from mm.config import NO_COMPETITOR
from mm.eval.metrics import KINDS
from mm.eval.runner import ScenarioResult
from mm.eval.stats import Estimate, bootstrap_ci
from mm.market import TakerKind

# Fixed colours, so a series keeps its colour across plots.
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#888888"
SERIES_COLOURS = (BLUE, ORANGE, GREEN)  # categorical order, also used by scripts/sweep_skew.py
KIND_COLOURS: dict[TakerKind, str] = {"noise": BLUE, "informed": ORANGE}
GRID_COLOUR = "#e0e0e0"
# Presentation choices, not model parameters.
ANATOMY_SCENARIO = "base"  # falls back to the first scenario when absent
ANATOMY_WINDOW = (1000, 1200)  # steps shown; clipped to the episode
MARKOUT_SCENARIOS = ("base", "toxic", "realistic_mix")  # those present; else the first three


def write_plots(results: list[ScenarioResult], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _plot_sharpe(results, directory / "sharpe_by_scenario.png")
    _plot_pnl_decomposition(results, directory / "pnl_decomposition.png")
    _plot_episode_anatomy(results, directory / "episode_anatomy.png")
    _plot_markouts(results, directory / "markouts.png")


def _estimate(result: ScenarioResult, column: str) -> Estimate:
    settings = result.config.evaluation
    values = [m.as_row()[column] for m in result.metrics]
    return bootstrap_ci(values, settings.bootstrap_resamples, settings.bootstrap_seed)


def _has_competitor(result: ScenarioResult) -> bool:
    return result.config.market.competitor != NO_COMPETITOR


def _plot_sharpe(results: list[ScenarioResult], path: Path) -> None:
    """Horizontal bars, first scenario at the top; competition scenarios in a second colour."""
    estimates = [_estimate(r, "sharpe") for r in results]
    y = np.arange(len(results))[::-1]
    fig = Figure(figsize=(8, 0.42 * len(results) + 1.4))
    ax = fig.subplots()
    labelled: set[str] = set()
    for yi, result, est in zip(y, results, estimates, strict=True):
        colour = GREY if _has_competitor(result) else BLUE
        group = "with a competing maker" if _has_competitor(result) else "market condition"
        label = None if group in labelled else group
        labelled.add(group)
        ax.barh(yi, est.mean, color=colour, height=0.65, label=label)
        ax.errorbar(est.mean, yi, xerr=[[est.mean - est.low], [est.high - est.mean]],
                    color="black", capsize=3, linewidth=1)
        ax.text(max(est.high, 0) + 0.08, yi, f"{est.mean:.2f}", va="center", fontsize=9)
    ax.set_yticks(y, [r.scenario for r in results])
    ax.axvline(0.0, color=GREY, linewidth=1)
    ax.set_xlabel("Sharpe (mean over seeds, 95% CI)")
    ax.set_title(f"{results[0].agent}: Sharpe by scenario, {len(results[0].seeds)} seeds")
    _style(ax, legend_loc="lower right")
    _save(fig, path)


def _plot_pnl_decomposition(results: list[ScenarioResult], path: Path) -> None:
    """Final PnL = spread capture + inventory PnL; bars for the parts, a dot for the total."""
    spread = [_estimate(r, "spread_capture").mean for r in results]
    inventory = [_estimate(r, "inventory_pnl").mean for r in results]
    final = [_estimate(r, "final_pnl").mean for r in results]
    y = np.arange(len(results))[::-1]
    fig = Figure(figsize=(8, 0.42 * len(results) + 1.4))
    ax = fig.subplots()
    ax.barh(y + 0.18, spread, height=0.36, color=GREEN, label="spread capture")
    ax.barh(y - 0.18, inventory, height=0.36, color=ORANGE, label="inventory PnL")
    ax.scatter(final, y, color="black", zorder=3, s=22, label="final PnL")
    ax.set_yticks(y, [r.scenario for r in results])
    ax.axvline(0.0, color=GREY, linewidth=1)
    ax.set_xlabel("Price units per episode (mean over seeds)")
    ax.set_title(f"{results[0].agent}: where the PnL comes from")
    _style(ax, legend_loc="lower right")
    _save(fig, path)


def _plot_episode_anatomy(results: list[ScenarioResult], path: Path) -> None:
    """One episode window: what the agent believes, where it quotes, who fills it, its inventory."""
    result = next((r for r in results if r.scenario == ANATOMY_SCENARIO), results[0])
    steps = result.example.steps
    start = min(ANATOMY_WINDOW[0], max(0, len(steps) - 1))
    end = min(ANATOMY_WINDOW[1], len(steps))
    window = steps[start:end]
    t = [s.step for s in window]

    fig = Figure(figsize=(10, 6.5))
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[3, 1.3])
    top.plot(t, [s.true_value for s in window], color="black", linewidth=1.4, label="true value")
    top.plot(t, [s.fair_value for s in window], color=BLUE, linewidth=1.4,
             label="agent's fair value")
    for side, name in (("bid_price", "bid"), ("ask_price", "ask")):
        prices = [getattr(s, side) for s in window]
        top.step(t, [np.nan if p is None else p for p in prices], where="post", color=GREY,
                 linewidth=0.9, linestyle="--", label=f"agent's {name}")
    for kind in KINDS:
        fills = [f for f in result.example.fills if start <= f.step < end and f.taker_kind == kind]
        if fills:
            top.scatter([f.step for f in fills], [f.price for f in fills], s=[6 * f.size for f in fills],
                        color=KIND_COLOURS[kind], zorder=3, label=f"fill vs {kind} taker")
    top.set_ylabel("Price (ticks)")
    top.set_title(f"{result.agent}: one {result.scenario} episode (seed {result.seeds[0]}), "
                  f"steps {start}-{end}")
    _style(top, legend_loc="upper left")
    bottom.step(t, [s.position for s in window], where="post", color=BLUE, linewidth=1.4)
    bottom.axhline(0.0, color=GREY, linewidth=1)
    bottom.set_ylabel("Inventory (lots)")
    bottom.set_xlabel("Step")
    _style(bottom, legend_loc=None)
    _save(fig, path)


def _plot_markouts(results: list[ScenarioResult], path: Path) -> None:
    chosen = [r for r in results if r.scenario in MARKOUT_SCENARIOS] or results[:3]
    fig = Figure(figsize=(4.2 * len(chosen), 4))
    axes = fig.subplots(1, len(chosen), sharey=True, squeeze=False)[0]
    for ax, result in zip(axes, chosen, strict=True):
        horizons = result.config.evaluation.markout_horizons
        for kind in KINDS:
            curve = [_mean_markout(result, kind, h) for h in horizons]
            if not all(math.isnan(v) for v in curve):
                ax.plot(horizons, curve, color=KIND_COLOURS[kind], linewidth=2, marker="o",
                        label=kind)
        ax.axhline(0.0, color=GREY, linewidth=1)
        ax.set_title(result.scenario)
        ax.set_xlabel("Steps after the fill")
        _style(ax)
    axes[0].set_ylabel("Markout per lot (price units)")
    fig.suptitle(f"{results[0].agent}: markout by taker kind, mean over {len(results[0].seeds)} "
                 "seeds (below 0 = the fill lost money)")
    _save(fig, path)


def _mean_markout(result: ScenarioResult, kind: TakerKind, horizon: int) -> float:
    """Mean over seeds that have fills of this kind; NaN when none do."""
    values = [m.markouts[(kind, horizon)] for m in result.metrics]
    present = [v for v in values if not math.isnan(v)]
    return float(np.mean(present)) if present else math.nan


LegendLoc = Literal["best", "upper left", "lower right"]


def _style(ax: Axes, legend_loc: LegendLoc | None = "best") -> None:
    ax.grid(color=GRID_COLOUR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if legend_loc is not None:
        ax.legend(frameon=False, loc=legend_loc, fontsize=8)


def _save(fig: Figure, path: Path) -> None:
    FigureCanvasAgg(fig)
    fig.tight_layout()
    fig.savefig(path, dpi=110)

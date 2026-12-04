"""Run one agent over scenarios x seeds and collect per-episode metrics."""

from collections.abc import Callable, Sequence
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field, replace
from pathlib import Path

from mm.agent import Agent
from mm.config import AgentConfig, SimConfig, load_config
from mm.eval.metrics import EpisodeMetrics, episode_metrics
from mm.simulation import EpisodeResult, run_episode


@dataclass(frozen=True)
class ScenarioResult:
    agent: str
    scenario: str
    seeds: tuple[int, ...]
    metrics: list[EpisodeMetrics]  # one per seed, in seed order
    example: EpisodeResult  # the first seed's full episode, for plots
    config: SimConfig  # the scenario's config; seed is that of the example
    # The competing maker's metrics per seed when the scenario has one (decision 12), else empty.
    competitor_metrics: list[EpisodeMetrics] = field(default_factory=list)


def evaluate(
    scenarios: Sequence[str],
    seeds: Sequence[int],
    n_steps: int,
    config_path: Path | None = None,
    agent: str | None = None,
    agent_config: AgentConfig | None = None,
    agent_factory: Callable[[SimConfig], Agent] | None = None,
    executor: Executor | None = None,
) -> list[ScenarioResult]:
    """Run one agent (default: the config's [agent] type) on every scenario and seed.

    `agent_config` replaces the file's [agent] section, e.g. to sweep a parameter.
    `agent_factory`, if given, builds each episode's agent instead of the registry, e.g. to wrap
    it and record its internal state; episodes run in scenario-then-seed order.
    `executor`, if given (and no `agent_factory`), runs the episodes in parallel; every episode
    has its own seeded RNG, so the results are identical and stay in scenario-then-seed order.
    """
    if not seeds:
        raise ValueError("at least one seed is required")
    if executor is not None and agent_factory is not None:
        raise ValueError("agent_factory runs in this process; it cannot be used with an executor")
    plans = []
    for name in scenarios:
        base = replace(load_config(config_path, scenario=name), n_steps=n_steps)
        if agent_config is not None:
            base = replace(base, agent=agent_config)
        agent_name = agent or base.agent.type
        base = replace(base, agent=replace(base.agent, type=agent_name))
        configs = [replace(base, seed=seed) for seed in seeds]
        # Submit every scenario before collecting any, so all workers stay busy.
        pending = [
            (executor or _INLINE).submit(
                _run_seed, c, i == 0, agent_factory(c) if agent_factory else None
            )
            for i, c in enumerate(configs)
        ]
        plans.append((agent_name, name, configs, pending))

    results = []
    for agent_name, name, configs, pending in plans:
        runs = [f.result() for f in pending]
        example = runs[0].episode
        assert example is not None  # the first seed always keeps its episode
        results.append(
            ScenarioResult(
                agent_name,
                name,
                tuple(seeds),
                [r.metrics for r in runs],
                example,
                configs[0],
                [r.competitor for r in runs if r.competitor is not None],
            )
        )
    return results


class _InlineExecutor(Executor):
    """Runs each task at submit time in this process: the default, sequential path."""

    def submit(self, fn, /, *args, **kwargs):  # type: ignore[no-untyped-def]
        future: Future[object] = Future()
        future.set_result(fn(*args, **kwargs))
        return future


_INLINE = _InlineExecutor()


@dataclass(frozen=True)
class _SeedRun:
    metrics: EpisodeMetrics
    competitor: EpisodeMetrics | None
    episode: EpisodeResult | None  # kept only for the example seed, to avoid copying every one


def _run_seed(config: SimConfig, keep_episode: bool, agent: Agent | None = None) -> _SeedRun:
    episode = run_episode(config, agent)
    competitor = _metrics(episode.competitor, config) if episode.competitor is not None else None
    return _SeedRun(_metrics(episode, config), competitor, episode if keep_episode else None)


def _metrics(episode: EpisodeResult, config: SimConfig) -> EpisodeMetrics:
    return episode_metrics(
        episode,
        tick_size=config.instrument.tick_size,
        fee_per_lot=config.engine.fee_per_lot,
        position_limit=config.risk.position_limit,
        horizons=config.evaluation.markout_horizons,
    )

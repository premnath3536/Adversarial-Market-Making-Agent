from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import pytest

from mm.agent import make_agent
from mm.config import DEFAULT_CONFIG_PATH, load_config, scenario_names
from mm.eval.cli import main
from mm.eval.plots import write_plots
from mm.eval.report import file_digest, write_episodes_csv, write_report
from mm.eval.runner import evaluate

SCENARIOS = ["no_informed", "base"]
SEEDS = [0, 1]
STEPS = 100


def run():
    return evaluate(SCENARIOS, SEEDS, STEPS)


def test_same_inputs_give_identical_csv_digest(tmp_path):
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    write_episodes_csv(run(), first)
    write_episodes_csv(run(), second)
    assert file_digest(first) == file_digest(second)


def test_csv_has_one_row_per_scenario_and_seed(tmp_path):
    path = tmp_path / "episodes.csv"
    write_episodes_csv(run(), path)
    lines = path.read_text().splitlines()
    assert lines[0].startswith("agent,scenario,seed,final_pnl")
    assert len(lines) == 1 + len(SCENARIOS) * len(SEEDS)


def test_report_and_plots_are_written(tmp_path):
    results = run()
    write_report([results], STEPS, tmp_path / "report.md")
    write_plots(results, tmp_path / "plots")
    report = (tmp_path / "report.md").read_text()
    assert "## Results" in report
    assert "Mean \\|q\\|" in report  # pipes escaped so the markdown table stays intact
    names = ("sharpe_by_scenario.png", "pnl_decomposition.png", "episode_anatomy.png", "markouts.png")
    for name in names:
        assert (tmp_path / "plots" / name).stat().st_size > 0
    assert sorted(p.name for p in (tmp_path / "plots").iterdir()) == sorted(names)


def test_evaluate_needs_at_least_one_seed():
    with pytest.raises(ValueError):
        evaluate(SCENARIOS, [], STEPS)


def test_cli_prints_digest_of_written_csv(tmp_path, capsys):
    args = ["--seeds", "dev", "--scenarios", "base", "--steps", "50", "--out", str(tmp_path)]
    main([*args, "--digest"])
    out = capsys.readouterr().out
    assert f"episodes.csv sha256: {file_digest(tmp_path / 'episodes.csv')}" in out


def test_cli_defaults_to_every_scenario_in_the_config(tmp_path, capsys):
    main(["--seeds", "dev", "--steps", "30", "--out", str(tmp_path)])
    lines = capsys.readouterr().out.splitlines()
    names = list(scenario_names())
    # lines: agent header, column header, rule, then one row per scenario
    assert [line.split()[0] for line in lines[3 : 3 + len(names)]] == names


def test_cli_prints_only_the_headline_metrics_for_the_default_agent(tmp_path, capsys):
    main(["--seeds", "dev", "--scenarios", "base", "--steps", "30", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert out.startswith("Agent final,")
    assert "Sharpe" in out and "Spread capture" not in out  # the rest is in report.md
    assert " − " not in out  # one agent: no paired comparisons
    assert "Spread capture" in (tmp_path / "report.md").read_text()


def test_cli_reads_the_given_config_file(tmp_path, capsys):
    path = tmp_path / "custom.toml"
    path.write_text(DEFAULT_CONFIG_PATH.read_text().replace("n_steps = 2000", "n_steps = 40"))
    main(["--config", str(path), "--seeds", "dev", "--scenarios", "base", "--out", str(tmp_path)])
    assert "40 steps per episode" in capsys.readouterr().out


def test_cli_rejects_unknown_scenario(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["--scenarios", "toxik", "--out", str(tmp_path)])
    assert "unknown scenario toxik" in capsys.readouterr().err


def test_agent_config_replaces_the_file_agent_section():
    agent = load_config().agent
    flat = replace(agent, type="skew", skew=replace(agent.skew, skew_per_lot=0.0))
    skew = evaluate(["base"], [0], STEPS, agent_config=flat)[0]
    naive = evaluate(["base"], [0], STEPS, agent="naive")[0]
    assert skew.agent == "skew"
    assert skew.metrics[0].as_row() == naive.metrics[0].as_row()


def test_parallel_evaluation_gives_the_same_csv_as_sequential(tmp_path):
    scenarios = ["base", "vs_v1"]  # vs_v1 also checks the competitor's metrics come back
    sequential, parallel = tmp_path / "seq.csv", tmp_path / "par.csv"
    write_episodes_csv(evaluate(scenarios, SEEDS, STEPS), sequential)
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = evaluate(scenarios, SEEDS, STEPS, executor=pool)
    write_episodes_csv(results, parallel)
    assert file_digest(sequential) == file_digest(parallel)
    assert [r.example for r in results] == [r.example for r in evaluate(scenarios, SEEDS, STEPS)]
    assert len(results[1].competitor_metrics) == len(SEEDS)


def test_agent_factory_cannot_be_combined_with_an_executor():
    with ProcessPoolExecutor(max_workers=1) as pool, pytest.raises(ValueError, match="executor"):
        evaluate(SCENARIOS, SEEDS, STEPS, agent_factory=make_agent, executor=pool)

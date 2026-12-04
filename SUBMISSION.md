**Submission Header:** Problem 3 – Adversarial Market-Making Agent

**Candidate Name:** Premnath A

**Institution & Roll Identifier:** Madras Institute of Technology | 2023503542

**GitHub Repository Link:** https://github.com/premnath3536/Adversarial-Market-Making-Agent

**Target Commit Hash:** a3bbe441a24a532e2de1f59f9ca6f99d2d3cca02

<!-- Strict limit: 800 words for the sections below. -->

## 1. Problem Definition

A market maker shows a bid and an ask and earns the gap when people trade with it. Informed traders know where the price is heading and trade only when my quote is wrong, so they cost money: adverse selection.

The job: earn the spread, lose little to informed traders, respect inventory limits, survive changing conditions or a rival.

## 2. Solution Approach with Use Case

I built the market, then improved the agent one idea at a time. Each idea was tuned on seeds 0–29 and had to beat a tuned control.

| Step | What I did | Why | Result (base) |
|---|---|---|---|
| 1 | Built the market: hidden value, ordinary and informed traders, order book, risk gate | No data; replayed trades can't react to quotes | Know who was informed |
| 2 | v0: fixed quotes around the last trade | Baseline | At the position limit 34% of the time |
| 3 | v1: skew quotes against inventory (Avellaneda–Stoikov) | Get out of positions | Never at the limit; Sharpe 0.18 |
| 4 | v2: Kalman fair value from order flow, parameters estimated from own fills | Last trade lags the true value; remove leaked parameters | Sharpe 1.10 |
| 5 | v3: widen after losing fills; v4: adapt to busier markets | Dodge informed traders; flow varies | v3 no gain (a 4-tick base spread did: 3.23); v4 flat held-out |
| 6 | Added a rival maker | Tournament rivals | A tighter rival takes most flow |
| 7 | v5: tune everything jointly for worst-case Sharpe | Settings interact | 4.61, half the drawdown, ~13% less PnL |
| 8 | v6: undercut when losing volume | Win flow back | Loses money; v5 stays final |

## 3. User Interface Design

No GUI: a config-driven CLI; `make run` prints a row per condition and writes a report, CSV and four plots.

**Tournament connector.** `python -m mm.live` (JSON lines, `docker run -i`), a Python API or HTTP feeds an external market to the same agent and risk gate; tests match its quotes to the simulator's tick for tick (`docs/connecting.md`).

## 4. System Architecture & Technical Approach

**Market.** True value V is a hidden random walk. Ordinary traders take a quote d ticks from V with probability e^(−kd); informed traders see V ten steps ahead.

**Final agent (v5).** A Kalman filter on net lots n taken from us: fv ← fv + K(n − E[n]), K = PH/(H²P + R). Quotes: reservation r = round(fv) − round(0.2·q), q = position; bid and ask r ∓ half-spread, 5 ticks, wider after losing fills; flow rate adapts.

- **Order book:** FIFO queue per price plus sorted price list: exact price-time priority.
- **Invariant monitor:** checks only what changed each step, so O(n) per episode instead of O(n²).

## 5. Invariants, Concurrency & Edge Conditions

| Invariant | Enforced by |
|---|---|
| Position limit, sane sizes and prices | `apply_gate`, the only path to the book |
| No self-cross, no crossing a rival | The gate rejects the quote |
| No double fills, PnL reconciles, book never crossed | Monitor after every step; halts on violation |
| Determinism | Seeded generators; CI compares digests |

Episodes are single-threaded and share nothing: no races. Tests cover price bands, partial fills, FIFO ties and rivals.

## 6. Empirical Benchmarks & Performance Metrics

Final agent (v5), held-out seeds 1000–1029, 2000 steps, tick 0.01, limit 50 lots, 15% informed (40% toxic). PnL in price units.

| Condition | Sharpe | PnL | Max drawdown |
|---|---|---|---|
| no_informed | 4.27 | 12.27 | 1.94 |
| base | 4.61 | 14.37 | 1.86 |
| toxic | 5.19 | 17.17 | 1.82 |
| uniform_takers | 2.46 | 6.83 | 2.13 |
| heavy_tail_takers | 4.41 | 14.03 | 1.88 |
| bursty_takers | 4.37 | 13.81 | 2.16 |
| heavy_tail_sizes | 3.48 | 10.91 | 2.16 |
| fat_tail_value | 4.72 | 14.68 | 1.73 |
| realistic_mix | 3.01 | 9.30 | 2.23 |
| vs_v1 | 0.29 | 0.50 | 2.86 |
| vs_tuned | 1.85 | 4.84 | 2.18 |
| vs_competitive | 2.51 | 6.92 | 2.14 |

- Sharpe beats v1 and v2-tuned significantly everywhere; worst-case Sharpe 4.23 dev, 4.27 held-out: no overfitting.
- `make run`: under 80 s cold on a 4-core CI runner (limit 180); ~75,000 steps/s (Apple M5).

## 7. Trade-Off Analysis & Scalability Limits

- **Simulation over replayed data:** simpler than a real market, so results may look better than live and the tuned edge may shrink. Checked against a day of BTCUSDT trades, bursty flow and fat tails.
- **Discrete steps over event time:** deterministic, no latency races.
- **Kalman and skew over ML:** derivable, hard to overfit, may leave edge.
- **Worst-case Sharpe over PnL:** steadier, ~13% less profit.
- **10× bottleneck:** `OrderBook.open_orders` scans every resting order per owner each step, so cost grows with makers × orders. Remedy: per-owner order index; independent seeds already parallelise and can shard across machines.

## 8. AI Assistance Audit Log

Claude Code (Claude Opus 5.5) wrote code; I settled designs and reviewed every PR.

- **Leaked parameters.** The agent got the simulator's true parameters, so v2 was right by construction. Fix: estimate them from training seeds.
- **Wrong toxicity score.** v3 marked fills against a fair value the fill itself moves, so markets without informed traders looked most toxic. A detection check caught it.

Full log: `docs/ai_audit_log.md`.

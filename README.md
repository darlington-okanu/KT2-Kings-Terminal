# KT-2 — King's Terminal 2

A market-structure **analysis and backtesting** system for XAUUSD (gold),
written in Python. KT-2 reads candle data, detects swings, breaks of
structure, fair value gaps and liquidity sweeps, scores how well those
signals line up ("confluence"), and backtests the resulting rules on
historical data — with a strict minimum 1:2 risk-to-reward filter and
walk-forward consistency checks.

## What KT-2 is — and is not

**KT-2 is a research tool.** It exists so you can test whether a set of
trading rules would have worked on data you supply, and understand why.

- ❌ It does **not** connect to any broker.
- ❌ It does **not** place orders or trade live. There is no execution code.
- ❌ It is **not** financial advice, and it makes no promise of profit.
- ✅ Results depend **entirely** on the data you feed it. Feed it synthetic
  sample data and you get synthetic sample results. Feed it five years of
  real H1 candles and you get a result about those five years — which
  still says nothing certain about the future.

> **A note on the built-in sample data:** KT-2 ships with a synthetic data
> generator so it runs with zero setup. On that random-walk sample data the
> default rules currently *lose* money (see "Reading the backtest report").
> That is the honest, expected behaviour: rules tested on random data
> should not magically win. Anyone showing you a backtest that only ever
> wins is showing you a curve-fit, a bug, or a sales pitch.

## Requirements

- Python **3.11 or newer**
- pandas, numpy (pytest to run the tests) — that's all.

## Setup

### macOS

```bash
cd kt2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
cd kt2
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Web interface (no Terminal typing needed)

The easiest way to use KT-2 on a Mac:

1. Double-click **`KT2 Web.command`** in this folder.
   (First time only, macOS may block it: right-click the file → **Open** → **Open**.)
2. Your browser opens by itself at <http://127.0.0.1:8765> — pick your
   data file (your real gold data is pre-selected when it's there), then
   press **Analyse** or **Run Backtest**.
3. Keep the small Terminal window open while you use it; close that
   window to stop KT-2.

The page runs on your computer only — nothing is sent anywhere. It uses
the same engine and the same defaults as the command line, so the
numbers match exactly. Two checkboxes on the page — **Fibonacci zone
bonus** and **Support/resistance zone bonus** — switch the two
optional extra scoring factors on (both start unticked, so the
original scoring is the default; see "The two extra scoring factors"
below). The page also has a **Refresh live data**
button: one press updates **every timeframe's data file at once** —
`xauusd_m1.csv`, `xauusd_m5.csv`, `xauusd_m15.csv`, `xauusd_h1.csv`,
`xauusd_h4.csv` and `xauusd_d1.csv` — pulling the latest bars from a
public gold-token (PAXG) feed and appending only the bars that are
new (existing rows are never rewritten, and each file's previous
contents are kept in a matching `.backup.csv` first). A file that
does not exist yet is created from fetched history: roughly the last
3 days for M1, 14 days for M5, 30 days for M15, 120 days for H1/H4
and 2 years for D1. The page reports how many bars each timeframe
gained. Picking a timeframe on the page automatically uses that
timeframe's own file. PAXG tracks spot gold
within ~0.5%, so the refreshed data is for analysis only — it is not
your broker's price. If there is no `.venv` yet and `uv` is
installed, the launcher sets the environment up for you on first run.

You can also start it by hand:

```bash
.venv/bin/python -m kt2.web
```

## Quick start

No data file needed — KT-2 falls back to generated sample data:

```bash
python -m kt2 analyse
python -m kt2 backtest
python -m kt2 backtest --equity equity.csv --walk-forward 3
```

With your own candles:

```bash
python -m kt2 analyse  --data xauusd_h1.csv --timeframe H4
python -m kt2 backtest --data xauusd_h1.csv
python -m kt2 backtest --data xauusd_h1.csv --account 10000 --risk 1 --min-score 50
```

Once the web page's **Refresh live data** button has created the
per-timeframe files, the CLI can run on them directly — each file is
already in its own timeframe, so no `--timeframe` is needed:

```bash
python -m kt2 analyse  --data xauusd_m15.csv
python -m kt2 backtest --data xauusd_m5.csv
python -m kt2 backtest --data xauusd_d1.csv
```

Run the tests:

```bash
python -m pytest tests/ -q
```

## Getting candle data (MT5 export)

1. Open MetaTrader 5 and the XAUUSD chart in the timeframe you want.
2. **Tools → History Center** (or press F2), select XAUUSD and the
   timeframe, then **Export**. Or right-click the chart → **Save as CSV**
   in newer builds.
3. KT-2 reads MT5 exports directly — the `<DATE> <TIME> <OPEN> ...`
   format with tabs or semicolons is handled automatically.

KT-2's own CSV format is simply:

```csv
time,open,high,low,close,volume
2024-01-02 09:00:00,2062.10,2065.00,2060.00,2064.00,1234
2024-01-02 10:00:00,2064.00,2066.00,2061.00,2062.00,1100
```

Columns: `time` (timestamp), `open`, `high`, `low`, `close`, `volume`.
If volume is missing it is treated as 0 — the analysis does not use it.

## How it works

| Module | What it does |
|---|---|
| `kt2/data.py` | Loads CSVs (plain or MT5-style) and resamples between timeframes (M15/H1/H4/D1…). |
| `kt2/sample_data.py` | Seeded synthetic XAUUSD generator, so everything runs out of the box. |
| `kt2/structure.py` | Swing highs/lows (fractals), HH/HL/LH/LL labels, BOS and CHoCH events. |
| `kt2/fvg.py` | Fair Value Gap detection (three-candle gaps) and mitigation/fill tracking. |
| `kt2/liquidity.py` | Liquidity sweeps (wick beyond a swing or equal highs/lows, close back inside) and equal-level detection. |
| `kt2/confluence.py` | Scores each candidate setup 0–100. Default scoring (the original): sweep 30, structure 25, FVG 20, bias 15, target 10. Two optional extra factors — Fibonacci retracement zone 10 and support/resistance zone 10 — are off by default; switching either on (`--fib` / `--zone`) moves to the extended weights: sweep 25, structure 20, FVG 15, higher-timeframe bias 10, available target 10, Fibonacci 10, S/R zone 10. |
| `kt2/risk.py` | Structural stop beyond the invalidation point, target at the next opposing level, **minimum 1:2 RR filter**, position size from account size and risk %. |
| `kt2/backtest.py` | Event-driven backtester plus walk-forward analysis. Spread and slippage live in `BacktestConfig` — one place only. |

### The rules, in plain English

1. Wait for a **liquidity sweep**: price raids a swing high/low (or equal
   highs/lows) and closes back inside. That failed move is the trigger.
2. Trade *against* the sweep: a swept low sets up a long, a swept high a short.
3. Score the setup with the **confluence** engine. Below the threshold
   (default 50/100), skip it.
4. Place the **stop** just beyond the sweep extreme — if price returns
   there, the idea was wrong.
5. Set the **target** at the next opposing swing/liquidity level. If that
   target is less than **twice** the distance to the stop, reject the trade.
6. Risk a fixed **1% of the account** per trade (configurable).

### The two extra scoring factors

Both are optional extras, **off by default**, and use only swing
points already confirmed at the entry candle (no lookahead). Switch
either on in the CLI with `--fib` / `--zone`, in the web UI with its
checkboxes, or in code with `BacktestConfig(use_fib=True,
use_zone=True)`. With both off — the default — the original scoring
weights (sweep 30, structure 25, FVG 20, bias 15, target 10) apply.
A factor that is on but not satisfied simply scores 0.

- **Fibonacci retracement (10 pts).** Take the most recent completed
  impulse leg — the last confirmed swing low → swing high for a long,
  mirrored for a short — and measure where the entry sits in its
  retracement. Inside the 61.8%–78.6% "optimal trade entry" zone: the
  full 10 points. In the neighbouring bands (50%–61.8% or 78.6%–88.6%):
  5 points. Anywhere else, or no valid leg: 0.
- **Support/resistance zones (10 pts).** Confirmed swing highs are
  clustered into resistance zones and swing lows into support zones
  (levels within 0.1% of each other count as one zone; its strength is
  its touch count). A long entering within 0.15% above the nearest
  support zone scores 10 if the zone has 2+ touches, 5 if it has 1.
  Shorts mirror this against the nearest resistance zone above.

## Reading the backtest report

```
Total trades     : 26
Win rate         : 11.5%
Average R        : -0.47R
Expectancy       : -0.47R per trade
Profit factor    : 0.49
Max drawdown     : $1,731.77 (16.4%)
```

- **R** is the amount risked on a trade. Losing at the stop = −1R (slightly
  more with slippage). Winning at a 1:2 target = +2R.
- **Expectancy** is the average R per trade. Positive expectancy over a
  large sample is the minimum bar for a rule set to be interesting;
  negative expectancy means the rules lost on that data. Full stop.
- **Win rate alone means nothing** — a 1:2 system can be profitable winning
  only 40% of the time, and a 90% win-rate system can still blow up.
- **Profit factor** = gross profit ÷ gross loss. Above 1.0 broke even or better.
- **Max drawdown** is the worst peak-to-trough fall of the equity curve —
  the pain you would have had to sit through.
- **Walk-forward** splits the data into sequential windows and runs the
  *same fixed rules* on each in-sample window and the following
  out-of-sample window. If out-of-sample results look nothing like
  in-sample ones, do not trust the rules on that data.

The numbers above are from the **synthetic sample data** (seed 42) and are
shown only so you can recognise the report's shape. They are not a claim
about any real market, strategy, or future result.

## Project layout

```
kt2/
  kt2/            the package (data, structure, fvg, liquidity,
                  confluence, risk, backtest, cli)
  tests/          pytest suite — small, hand-checkable fixtures
  requirements.txt
  README.md
```

## Licence / disclaimer

Personal research software. Not financial advice. Trading involves
substantial risk of loss; backtested performance — on any data, from any
tool — does not guarantee future results.

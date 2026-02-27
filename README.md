# EdgeDetector

**Universal Prediction Market Edge Detection Framework**

A comprehensive Python framework for monitoring prediction markets across multiple platforms, detecting cross-platform arbitrage, tracking calibration accuracy, managing risk, and executing optimal trades.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)

---

## Features

- **Multi-Platform Monitoring** — Real-time polling of Polymarket, Kalshi, Metaculus, and Manifold Markets
- **Cross-Platform Arbitrage** — Automatic detection of the same question priced differently across platforms
- **Calibration Engine** — Brier score tracking, calibration curves, overconfidence detection, and automatic probability adjustment
- **Pattern Recognition** — Correlation detection, information cascades, liquidity regime analysis, stale market detection
- **Portfolio & Risk Management** — Kelly criterion with shrinkage, correlation-adjusted sizing, drawdown limits, diversification scoring
- **Execution Layer** — Smart order routing, slippage estimation, timing optimization, transaction cost tracking
- **Web Dashboard** — Beautiful real-time dashboard with WebSocket updates, dark theme UI
- **CLI Interface** — Command-line tools for scanning, monitoring, and reporting

---

## Architecture

```
edgedetector/
├── market_monitors/      # Platform API clients
│   ├── polymarket.py     # Polymarket Gamma + CLOB APIs
│   ├── kalshi.py         # Kalshi REST API with HMAC auth
│   ├── metaculus.py      # Metaculus community predictions
│   ├── manifold.py       # Manifold Markets API
│   └── aggregator.py     # Cross-platform aggregation & matching
├── calibration/
│   └── engine.py         # Brier scores, calibration curves, adjustments
├── pattern_recognition/
│   └── engine.py         # Correlations, cascades, liquidity regimes
├── portfolio/
│   └── manager.py        # Kelly sizing, risk limits, capital allocation
├── execution/
│   └── engine.py         # Order routing, slippage, timing
├── reporting/
│   └── dashboard.py      # Rich terminal + report generation
├── webapp/
│   ├── app.py            # FastAPI server with WebSocket
│   └── static/index.html # Single-page dashboard UI
├── models/               # Pydantic data models
├── utils/                # Config, database, rate limiting
├── orchestrator.py       # Main pipeline coordinator
└── cli.py                # Click CLI entry point
```

---

## Installation on macOS

### Prerequisites

- **Python 3.10+** (3.11 or 3.12 recommended)
- **pip** (comes with Python)
- **Git**

### Step 1: Install Python (if needed)

Using [Homebrew](https://brew.sh/):

```bash
# Install Homebrew if you don't have it
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install Python
brew install python@3.12
```

Or download from [python.org](https://www.python.org/downloads/).

### Step 2: Clone the Repository

```bash
git clone https://github.com/powoso/Claude-edgedetector.git
cd Claude-edgedetector
```

### Step 3: Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
# Install the package with all dependencies
pip install -e .

# For development (includes testing tools)
pip install -e ".[dev]"
```

### Step 5: Configure API Keys (Optional)

Create a `.env` file or export environment variables for platform API access:

```bash
# Kalshi (required for authenticated trading endpoints)
export KALSHI_API_KEY="your-api-key"
export KALSHI_API_SECRET="your-api-secret"

# Other platforms (optional, for higher rate limits)
export POLYMARKET_API_KEY="your-key"
export METACULUS_API_KEY="your-key"
export MANIFOLD_API_KEY="your-key"

# Custom database path (default: sqlite in current directory)
export EDGEDETECTOR_DATABASE_URL="sqlite+aiosqlite:///path/to/your.db"

# Custom bankroll
export EDGEDETECTOR_BANKROLL="10000"
```

> **Note:** Public market data from Polymarket, Metaculus, and Manifold does not require API keys. Kalshi public endpoints work without auth. Keys are only needed for trading.

---

## Usage

### Web Dashboard (Recommended)

Start the web dashboard with a beautiful real-time UI:

```bash
edgedetector web
```

Then open [http://localhost:8000](http://localhost:8000) in your browser.

The dashboard features:
- Real-time portfolio P&L tracking
- Market browser with multi-platform data
- Cross-platform arbitrage detection
- Risk exposure visualization
- Live signal feed (price movers, volume spikes)
- Calibration performance tracking

### CLI Commands

```bash
# Run a single scan across all platforms
edgedetector scan

# Run continuous monitoring (polls every 60 seconds)
edgedetector monitor --interval 60

# Show the terminal dashboard
edgedetector dashboard

# Generate a monthly performance report
edgedetector report

# Start the web UI
edgedetector web

# Verbose logging
edgedetector --log-level DEBUG scan
```

### Python API

```python
import asyncio
from edgedetector.orchestrator import EdgeDetector

async def main():
    detector = EdgeDetector()

    # Run a single scan
    summary = await detector.scan_once()
    print(f"Found {summary['total_markets']} markets")
    print(f"Arbitrage opportunities: {summary['arbitrage_opportunities']}")

    # Access components directly
    matches = detector.aggregator.cross_matches
    for match in matches:
        if match.arbitrage_opportunity > 0:
            print(f"  {match.question_summary}: {match.arbitrage_opportunity:.4f}")

    # Record and track predictions
    pred = detector.calibration.record_prediction(
        platform="polymarket",
        platform_market_id="some-market-id",
        market_title="Will X happen?",
        domain="politics",
        model_name="my_model",
        predicted_probability=0.72,
        market_price=0.55,
    )

    # Get position sizing
    sizing = detector.portfolio.compute_position_size(
        edge=0.17,
        market_price=0.55,
        liquidity=50000,
        volume_24h=200000,
        domain="politics",
    )
    print(f"Recommended position: ${sizing['dollar_size']:.2f}")

    await detector.shutdown()

asyncio.run(main())
```

---

## Configuration

Edit `config/default.toml` to customize:

```toml
[general]
database_url = "sqlite+aiosqlite:///edgedetector.db"
poll_interval_seconds = 60

[portfolio]
kelly_fraction = 0.5          # half-Kelly default
correlated_kelly_fraction = 0.25
max_position_pct = 0.10       # max 10% of bankroll per position
max_drawdown_pct = 0.20       # 20% drawdown triggers reduction
total_bankroll = 10000.0
min_edge_threshold = 0.02     # minimum 2% edge

[execution]
max_slippage_pct = 0.02
timing_optimization = true
```

---

## Running Tests

```bash
# Run all tests
pytest

# With coverage
pytest --cov=edgedetector --cov-report=term-missing

# Specific test file
pytest tests/test_calibration.py -v
```

---

## How It Works

### 1. Market Monitoring
The framework polls all enabled platforms concurrently, normalizing market data into a unified `Market` model. Each poll captures price, volume, liquidity, and trader count.

### 2. Cross-Platform Matching
Markets are matched across platforms using Jaccard similarity on normalized titles. When the same question appears on multiple platforms at different prices, arbitrage is computed: `arb = 1.0 - (best_yes + best_no)`.

### 3. Calibration Tracking
Every prediction is tracked against its outcome. Brier scores are computed per domain and model. Calibration curves reveal systematic biases, and detected overconfidence is automatically used to shrink future probabilities toward 0.5.

### 4. Position Sizing
The Kelly criterion determines optimal bet size based on edge and odds. Half-Kelly is used by default for safety; quarter-Kelly for correlated positions. Additional constraints include liquidity caps, domain concentration limits, and drawdown protection.

### 5. Execution
Orders are routed to the cheapest platform. Slippage is estimated using a square-root market impact model. Timing recommendations flag when markets are likely most mispriced (weekends, overnight).

---

## License

MIT

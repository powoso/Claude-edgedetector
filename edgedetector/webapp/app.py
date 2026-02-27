"""FastAPI web application serving the EdgeDetector dashboard."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from edgedetector.orchestrator import EdgeDetector

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

# Global detector instance
_detector: Optional[EdgeDetector] = None
_scan_task: Optional[asyncio.Task] = None
_ws_clients: list[WebSocket] = []


async def _background_scanner():
    """Background task that scans markets periodically and pushes updates to websocket clients."""
    global _detector
    while True:
        try:
            if _detector:
                await _detector.scan_once()
                data = _build_dashboard_data()
                # Push to all connected clients
                disconnected = []
                for ws in _ws_clients:
                    try:
                        await ws.send_json(data)
                    except Exception:
                        disconnected.append(ws)
                for ws in disconnected:
                    _ws_clients.remove(ws)
        except Exception as e:
            logger.error(f"Background scan error: {e}", exc_info=True)
        await asyncio.sleep(_detector._poll_interval if _detector else 60)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _detector, _scan_task
    _detector = EdgeDetector()
    _scan_task = asyncio.create_task(_background_scanner())
    logger.info("EdgeDetector web app started")
    yield
    if _scan_task:
        _scan_task.cancel()
    if _detector:
        await _detector.shutdown()


app = FastAPI(
    title="EdgeDetector",
    description="Universal Prediction Market Edge Detection Framework",
    version="0.1.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _build_dashboard_data() -> dict:
    """Build the full dashboard data payload."""
    if not _detector:
        return {"error": "Detector not initialized"}

    metrics = _detector.portfolio.get_risk_metrics()
    tx_summary = _detector.execution.get_transaction_summary()
    domain_scores = _detector.calibration.get_domain_scores()

    # Markets by platform
    markets_summary = {}
    for platform, market_list in _detector.aggregator.markets.items():
        markets_summary[platform.value] = {
            "count": len(market_list),
            "markets": [
                {
                    "id": m.platform_id,
                    "title": m.title,
                    "yes_price": m.yes_price,
                    "volume_24h": m.volume_24h,
                    "liquidity": m.liquidity,
                    "num_traders": m.num_traders,
                    "url": m.url,
                    "category": m.category,
                    "close_date": m.close_date.isoformat() if m.close_date else None,
                }
                for m in sorted(market_list, key=lambda x: x.volume_24h, reverse=True)[:50]
            ],
        }

    # Cross-platform matches
    matches = [
        {
            "match_id": m.match_id,
            "question": m.question_summary,
            "platforms": [mk.platform.value for mk in m.markets],
            "prices": {mk.platform.value: mk.yes_price for mk in m.markets},
            "price_divergence": m.price_divergence,
            "arbitrage": m.arbitrage_opportunity,
            "best_yes": {
                "price": m.best_yes_price,
                "platform": m.best_yes_platform.value if m.best_yes_platform else None,
            },
            "best_no": {
                "price": m.best_no_price,
                "platform": m.best_no_platform.value if m.best_no_platform else None,
            },
        }
        for m in _detector.aggregator.cross_matches[:30]
    ]

    # Positions
    positions = [
        {
            "id": p.position_id[:8],
            "platform": p.platform,
            "title": p.market_title,
            "side": p.side.value,
            "entry": p.entry_price,
            "current": p.current_price,
            "quantity": p.quantity,
            "pnl": p.unrealized_pnl,
            "domain": p.domain,
        }
        for p in _detector.portfolio.positions.values()
    ]

    # Calibration
    cal_data = [
        {
            "domain": s.domain,
            "model": s.model_name,
            "predictions": s.total_predictions,
            "resolved": s.resolved_predictions,
            "brier": s.mean_brier_score,
            "hit_rate": s.hit_rate,
            "cal_error": s.calibration_error if s.calibration_error == s.calibration_error else None,
            "avg_edge": s.mean_edge,
        }
        for s in domain_scores
    ]

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "portfolio": {
            "bankroll": metrics.total_bankroll,
            "deployed": metrics.deployed_capital,
            "available": metrics.available_capital,
            "positions": metrics.total_positions,
            "unrealized_pnl": metrics.total_unrealized_pnl,
            "realized_pnl": metrics.total_realized_pnl,
            "net_pnl": metrics.net_pnl,
            "fees": metrics.total_fees,
            "drawdown": metrics.current_drawdown_pct,
            "drawdown_breached": metrics.drawdown_limit_breached,
            "diversification": metrics.diversification_score,
            "max_position_pct": metrics.max_single_position_pct,
            "directional_exposure": metrics.directional_exposure,
            "domain_exposure": metrics.domain_exposure,
            "platform_exposure": metrics.platform_exposure,
            "corr_group_exposure": metrics.correlation_group_exposure,
        },
        "markets": markets_summary,
        "matches": matches,
        "positions": positions,
        "calibration": cal_data,
        "transactions": tx_summary,
        "signals": {
            "price_movers": _detector.aggregator.get_price_movers()[:20],
            "volume_spikes": _detector.aggregator.detect_volume_spikes()[:20],
        },
    }


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main dashboard page."""
    html_path = STATIC_DIR / "index.html"
    return html_path.read_text()


@app.get("/api/dashboard")
async def api_dashboard():
    """Get full dashboard data."""
    return _build_dashboard_data()


@app.get("/api/markets")
async def api_markets(platform: Optional[str] = None):
    """Get markets, optionally filtered by platform."""
    if not _detector:
        return {"markets": []}
    all_markets = []
    for p, market_list in _detector.aggregator.markets.items():
        if platform and p.value != platform:
            continue
        for m in market_list:
            all_markets.append({
                "platform": p.value,
                "id": m.platform_id,
                "title": m.title,
                "yes_price": m.yes_price,
                "volume_24h": m.volume_24h,
                "liquidity": m.liquidity,
                "url": m.url,
            })
    all_markets.sort(key=lambda x: x["volume_24h"], reverse=True)
    return {"markets": all_markets[:200]}


@app.get("/api/arbitrage")
async def api_arbitrage():
    """Get cross-platform arbitrage opportunities."""
    if not _detector:
        return {"opportunities": []}
    matches = _detector.aggregator.cross_matches
    return {
        "opportunities": [
            {
                "question": m.question_summary,
                "platforms": [mk.platform.value for mk in m.markets],
                "divergence": m.price_divergence,
                "arbitrage": m.arbitrage_opportunity,
            }
            for m in matches
            if m.arbitrage_opportunity > 0.001
        ]
    }


@app.get("/api/portfolio")
async def api_portfolio():
    """Get portfolio and risk metrics."""
    if not _detector:
        return {}
    return _detector.portfolio.get_risk_metrics().model_dump()


@app.get("/api/calibration")
async def api_calibration():
    """Get calibration data."""
    if not _detector:
        return {"scores": [], "bins": []}
    scores = _detector.calibration.get_domain_scores()
    bins = _detector.calibration.build_calibration_curve()
    return {
        "scores": [s.model_dump() for s in scores],
        "bins": [b.model_dump() for b in bins],
    }


@app.post("/api/scan")
async def api_trigger_scan():
    """Trigger an immediate scan cycle."""
    if not _detector:
        return {"error": "Detector not initialized"}
    summary = await _detector.scan_once()
    return summary


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """WebSocket for real-time dashboard updates."""
    await ws.accept()
    _ws_clients.append(ws)
    try:
        # Send initial data
        data = _build_dashboard_data()
        await ws.send_json(data)
        # Keep alive
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        if ws in _ws_clients:
            _ws_clients.remove(ws)


def start_server(host: str = "0.0.0.0", port: int = 8000):
    """Start the web server."""
    uvicorn.run(app, host=host, port=port, log_level="info")

"""CLI entry point for the edge detector."""

from __future__ import annotations

import asyncio
import logging
import sys

import click
from rich.logging import RichHandler


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True)],
    )


@click.group()
@click.option("--log-level", default="INFO", help="Logging level")
def main(log_level: str) -> None:
    """EdgeDetector - Universal Prediction Market Edge Detection Framework."""
    setup_logging(log_level)


@main.command()
@click.option("--limit", default=50, help="Markets per platform")
def scan(limit: int) -> None:
    """Run a single scan cycle across all platforms."""
    from edgedetector.orchestrator import EdgeDetector

    async def _run():
        detector = EdgeDetector()
        try:
            summary = await detector.scan_once()
            detector.dashboard.show_full_dashboard(
                opportunities=detector._build_opportunities(
                    detector.aggregator.cross_matches,
                    detector.aggregator.get_price_movers(),
                    detector.aggregator.detect_volume_spikes(),
                    detector.patterns.detect_stale_markets(),
                ),
                matches=detector.aggregator.cross_matches,
            )
        finally:
            await detector.shutdown()

    asyncio.run(_run())


@main.command()
@click.option("--interval", default=60, help="Poll interval in seconds")
def monitor(interval: int) -> None:
    """Run continuous market monitoring."""
    from edgedetector.orchestrator import EdgeDetector

    async def _run():
        detector = EdgeDetector()
        detector._poll_interval = interval
        try:
            await detector.run_continuous()
        except KeyboardInterrupt:
            pass
        finally:
            await detector.shutdown()

    asyncio.run(_run())


@main.command()
def dashboard() -> None:
    """Show the current dashboard (from saved state)."""
    from edgedetector.orchestrator import EdgeDetector

    detector = EdgeDetector()
    detector.dashboard.show_full_dashboard()


@main.command()
def report() -> None:
    """Generate a monthly performance report."""
    from edgedetector.orchestrator import EdgeDetector

    detector = EdgeDetector()
    path = detector.dashboard.generate_monthly_report()
    click.echo(f"Report saved to: {path}")


@main.command()
def web() -> None:
    """Start the web dashboard."""
    from edgedetector.webapp.app import start_server

    start_server()


if __name__ == "__main__":
    main()

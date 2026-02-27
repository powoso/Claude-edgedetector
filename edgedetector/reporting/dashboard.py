"""Reporting Dashboard.

Real-time P&L, edge opportunities, performance attribution,
risk exposure summary, and automated report generation.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from edgedetector.calibration.engine import CalibrationEngine
from edgedetector.execution.engine import ExecutionEngine
from edgedetector.models.markets import CrossPlatformMatch, Market
from edgedetector.models.portfolio import RiskMetrics
from edgedetector.portfolio.manager import PortfolioManager
from edgedetector.utils.config import get_section

logger = logging.getLogger(__name__)


class Dashboard:
    """Generates comprehensive reports and terminal-based dashboards."""

    def __init__(
        self,
        portfolio: PortfolioManager,
        calibration: CalibrationEngine,
        execution: ExecutionEngine,
    ) -> None:
        self.portfolio = portfolio
        self.calibration = calibration
        self.execution = execution
        self.console = Console()

        config = get_section("reporting")
        self.output_dir = Path(config.get("report_output_dir", "reports"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def show_portfolio_summary(self) -> None:
        """Display real-time P&L across all positions and platforms."""
        metrics = self.portfolio.get_risk_metrics()

        table = Table(title="Portfolio Summary", show_header=True, header_style="bold cyan")
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")

        table.add_row("Total Bankroll", f"${metrics.total_bankroll:,.2f}")
        table.add_row("Deployed Capital", f"${metrics.deployed_capital:,.2f}")
        table.add_row("Available Capital", f"${metrics.available_capital:,.2f}")
        table.add_row("Open Positions", str(metrics.total_positions))
        table.add_row("", "")

        pnl_style = "green" if metrics.net_pnl >= 0 else "red"
        table.add_row("Unrealized P&L", Text(f"${metrics.total_unrealized_pnl:+,.2f}", style=pnl_style))
        table.add_row("Realized P&L", Text(f"${metrics.total_realized_pnl:+,.2f}", style=pnl_style))
        table.add_row("Total Fees", f"${metrics.total_fees:,.2f}")
        table.add_row("Net P&L", Text(f"${metrics.net_pnl:+,.2f}", style="bold " + pnl_style))
        table.add_row("", "")

        dd_style = "red" if metrics.drawdown_limit_breached else "yellow"
        table.add_row("Current Drawdown", Text(f"{metrics.current_drawdown_pct:.1%}", style=dd_style))
        table.add_row("Diversification Score", f"{metrics.diversification_score:.2f}")
        table.add_row("Max Single Position", f"{metrics.max_single_position_pct:.1%}")
        table.add_row("Directional Exposure", f"${metrics.directional_exposure:+,.2f}")

        self.console.print(table)

    def show_positions(self) -> None:
        """Display all open positions."""
        if not self.portfolio.positions:
            self.console.print("[dim]No open positions.[/dim]")
            return

        table = Table(title="Open Positions", show_header=True, header_style="bold cyan")
        table.add_column("Platform")
        table.add_column("Market", max_width=40)
        table.add_column("Side")
        table.add_column("Entry", justify="right")
        table.add_column("Current", justify="right")
        table.add_column("Qty", justify="right")
        table.add_column("P&L", justify="right")
        table.add_column("Domain")

        for pos in self.portfolio.positions.values():
            pnl_style = "green" if pos.unrealized_pnl >= 0 else "red"
            table.add_row(
                pos.platform,
                pos.market_title[:40],
                pos.side.value.upper(),
                f"{pos.entry_price:.4f}",
                f"{pos.current_price:.4f}",
                f"{pos.quantity:.2f}",
                Text(f"${pos.unrealized_pnl:+.2f}", style=pnl_style),
                pos.domain,
            )

        self.console.print(table)

    def show_edge_opportunities(
        self,
        opportunities: list[dict],
        top_n: int = 20,
    ) -> None:
        """Display active edge opportunities ranked by EV."""
        table = Table(
            title="Edge Opportunities (Ranked by Adjusted EV)",
            show_header=True,
            header_style="bold green",
        )
        table.add_column("#", justify="right")
        table.add_column("Platform")
        table.add_column("Market", max_width=40)
        table.add_column("Edge", justify="right")
        table.add_column("Price", justify="right")
        table.add_column("Liquidity", justify="right")
        table.add_column("Adj. EV", justify="right")
        table.add_column("Alloc $", justify="right")

        for i, opp in enumerate(opportunities[:top_n], 1):
            edge = opp.get("edge", 0)
            edge_style = "green" if edge > 0 else "red"
            table.add_row(
                str(i),
                opp.get("platform", "?"),
                opp.get("market_title", opp.get("market_key", "?"))[:40],
                Text(f"{edge:+.4f}", style=edge_style),
                f"{opp.get('market_price', 0):.4f}",
                f"${opp.get('liquidity', 0):,.0f}",
                f"${opp.get('adjusted_ev', opp.get('raw_ev', 0)):,.2f}",
                f"${opp.get('allocated_dollars', 0):,.2f}",
            )

        self.console.print(table)

    def show_arbitrage_opportunities(self, matches: list[CrossPlatformMatch]) -> None:
        """Display cross-platform arbitrage opportunities."""
        arb_matches = [m for m in matches if m.arbitrage_opportunity > 0.001]

        if not arb_matches:
            self.console.print("[dim]No arbitrage opportunities detected.[/dim]")
            return

        table = Table(
            title="Cross-Platform Arbitrage Opportunities",
            show_header=True,
            header_style="bold yellow",
        )
        table.add_column("Question", max_width=50)
        table.add_column("Platforms")
        table.add_column("Price Div.", justify="right")
        table.add_column("Arb Profit", justify="right")
        table.add_column("Best YES", justify="right")
        table.add_column("Best NO", justify="right")

        for match in arb_matches:
            platforms = ", ".join(m.platform.value for m in match.markets)
            table.add_row(
                match.question_summary[:50],
                platforms,
                f"{match.price_divergence:.4f}",
                Text(f"{match.arbitrage_opportunity:.4f}", style="green"),
                f"{match.best_yes_price:.4f} ({match.best_yes_platform.value if match.best_yes_platform else '?'})",
                f"{match.best_no_price:.4f} ({match.best_no_platform.value if match.best_no_platform else '?'})",
            )

        self.console.print(table)

    def show_calibration_summary(self) -> None:
        """Display calibration performance across domains."""
        scores = self.calibration.get_domain_scores()
        if not scores:
            self.console.print("[dim]No calibration data yet.[/dim]")
            return

        table = Table(
            title="Calibration Performance by Domain",
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("Domain")
        table.add_column("Model")
        table.add_column("Predictions", justify="right")
        table.add_column("Resolved", justify="right")
        table.add_column("Brier Score", justify="right")
        table.add_column("Hit Rate", justify="right")
        table.add_column("Cal. Error", justify="right")
        table.add_column("Avg Edge", justify="right")

        for s in scores:
            brier_style = "green" if s.mean_brier_score < 0.25 else "yellow" if s.mean_brier_score < 0.35 else "red"
            table.add_row(
                s.domain,
                s.model_name,
                str(s.total_predictions),
                str(s.resolved_predictions),
                Text(f"{s.mean_brier_score:.4f}", style=brier_style),
                f"{s.hit_rate:.1%}",
                f"{s.calibration_error:.4f}" if not (s.calibration_error != s.calibration_error) else "N/A",
                f"{s.mean_edge:+.4f}",
            )

        self.console.print(table)

    def show_risk_exposure(self) -> None:
        """Display risk exposure summary."""
        metrics = self.portfolio.get_risk_metrics()

        # Domain exposure
        if metrics.domain_exposure:
            table = Table(title="Domain Exposure", show_header=True, header_style="bold")
            table.add_column("Domain")
            table.add_column("Capital", justify="right")
            table.add_column("% of Bankroll", justify="right")

            for domain, capital in sorted(
                metrics.domain_exposure.items(), key=lambda x: x[1], reverse=True
            ):
                pct = capital / metrics.total_bankroll * 100 if metrics.total_bankroll > 0 else 0
                table.add_row(domain, f"${capital:,.2f}", f"{pct:.1f}%")
            self.console.print(table)

        # Platform exposure
        if metrics.platform_exposure:
            table = Table(title="Platform Exposure", show_header=True, header_style="bold")
            table.add_column("Platform")
            table.add_column("Capital", justify="right")
            table.add_column("% of Bankroll", justify="right")

            for platform, capital in sorted(
                metrics.platform_exposure.items(), key=lambda x: x[1], reverse=True
            ):
                pct = capital / metrics.total_bankroll * 100 if metrics.total_bankroll > 0 else 0
                table.add_row(platform, f"${capital:,.2f}", f"{pct:.1f}%")
            self.console.print(table)

        # Correlation groups
        if metrics.correlation_group_exposure:
            table = Table(title="Correlation Group Exposure", show_header=True, header_style="bold")
            table.add_column("Group")
            table.add_column("Capital", justify="right")
            table.add_column("% of Bankroll", justify="right")

            for group, capital in sorted(
                metrics.correlation_group_exposure.items(), key=lambda x: x[1], reverse=True
            ):
                pct = capital / metrics.total_bankroll * 100 if metrics.total_bankroll > 0 else 0
                style = "red" if pct > 25 else "yellow" if pct > 15 else ""
                table.add_row(group, f"${capital:,.2f}", Text(f"{pct:.1f}%", style=style))
            self.console.print(table)

    def show_transaction_costs(self) -> None:
        """Display transaction cost analysis."""
        summary = self.execution.get_transaction_summary()

        table = Table(title="Transaction Costs", show_header=True, header_style="bold")
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")

        table.add_row("Total Orders Executed", str(summary["total_orders"]))
        table.add_row("Total Fees", f"${summary['total_fees']:,.4f}")
        table.add_row("Avg Slippage", f"{summary.get('avg_slippage_pct', 0):.4f}")
        table.add_row("Max Slippage", f"{summary.get('max_slippage_pct', 0):.4f}")
        table.add_row("Gross Trade Value", f"${summary.get('gross_trade_value', 0):,.2f}")
        table.add_row("Net After Costs", f"${summary.get('net_after_costs', 0):,.2f}")

        self.console.print(table)

        # Per-platform costs
        by_platform = summary.get("by_platform", {})
        if by_platform:
            pt = Table(title="Costs by Platform", show_header=True, header_style="bold")
            pt.add_column("Platform")
            pt.add_column("Orders", justify="right")
            pt.add_column("Fees", justify="right")
            pt.add_column("Avg Slippage", justify="right")

            for platform, stats in by_platform.items():
                pt.add_row(
                    platform,
                    str(stats["orders"]),
                    f"${stats['total_fees']:,.4f}",
                    f"{stats['avg_slippage']:.4f}",
                )
            self.console.print(pt)

    def show_full_dashboard(
        self,
        opportunities: list[dict] | None = None,
        matches: list[CrossPlatformMatch] | None = None,
    ) -> None:
        """Display the complete dashboard."""
        self.console.print(Panel.fit(
            "[bold cyan]Edge Detector Dashboard[/bold cyan]\n"
            f"[dim]{datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}[/dim]",
        ))
        self.console.print()

        self.show_portfolio_summary()
        self.console.print()

        self.show_positions()
        self.console.print()

        if opportunities:
            self.show_edge_opportunities(opportunities)
            self.console.print()

        if matches:
            self.show_arbitrage_opportunities(matches)
            self.console.print()

        self.show_calibration_summary()
        self.console.print()

        self.show_risk_exposure()
        self.console.print()

        self.show_transaction_costs()

    def generate_monthly_report(self) -> Path:
        """Generate a comprehensive monthly performance report as JSON."""
        metrics = self.portfolio.get_risk_metrics()
        tx_summary = self.execution.get_transaction_summary()
        domain_scores = self.calibration.get_domain_scores()

        # Performance attribution
        attribution = {}
        for pos in self.portfolio.closed_positions:
            domain = pos.domain or "unknown"
            if domain not in attribution:
                attribution[domain] = {"pnl": 0.0, "trades": 0, "wins": 0}
            attribution[domain]["pnl"] += pos.realized_pnl
            attribution[domain]["trades"] += 1
            if pos.realized_pnl > 0:
                attribution[domain]["wins"] += 1

        report = {
            "report_date": datetime.utcnow().isoformat(),
            "period": "monthly",
            "portfolio": {
                "bankroll": metrics.total_bankroll,
                "deployed": metrics.deployed_capital,
                "open_positions": metrics.total_positions,
                "net_pnl": metrics.net_pnl,
                "realized_pnl": metrics.total_realized_pnl,
                "unrealized_pnl": metrics.total_unrealized_pnl,
                "max_drawdown": metrics.max_drawdown_pct,
                "diversification": metrics.diversification_score,
            },
            "transaction_costs": tx_summary,
            "calibration": [
                {
                    "domain": s.domain,
                    "model": s.model_name,
                    "brier_score": s.mean_brier_score,
                    "hit_rate": s.hit_rate,
                    "predictions": s.total_predictions,
                }
                for s in domain_scores
            ],
            "performance_attribution": attribution,
            "domain_exposure": metrics.domain_exposure,
            "platform_exposure": metrics.platform_exposure,
        }

        filename = f"report_{datetime.utcnow().strftime('%Y_%m')}.json"
        filepath = self.output_dir / filename
        with open(filepath, "w") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Monthly report saved to {filepath}")
        return filepath

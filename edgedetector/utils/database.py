"""Database management using SQLAlchemy async."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from edgedetector.utils.config import get_section


class Base(DeclarativeBase):
    pass


class MarketRecord(Base):
    __tablename__ = "markets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    platform = Column(String(50), nullable=False, index=True)
    platform_id = Column(String(255), nullable=False, index=True)
    title = Column(Text, nullable=False)
    description = Column(Text, default="")
    category = Column(String(100), default="")
    url = Column(Text, default="")
    yes_price = Column(Float, default=0.5)
    no_price = Column(Float, default=0.5)
    volume_24h = Column(Float, default=0.0)
    total_volume = Column(Float, default=0.0)
    liquidity = Column(Float, default=0.0)
    num_traders = Column(Integer, default=0)
    created_at = Column(DateTime)
    close_date = Column(DateTime)
    resolved = Column(Boolean, default=False)
    resolution = Column(Boolean, nullable=True)
    tags = Column(Text, default="[]")  # JSON array
    last_updated = Column(DateTime, default=datetime.utcnow)

    def get_tags(self) -> list[str]:
        return json.loads(self.tags) if self.tags else []


class SnapshotRecord(Base):
    __tablename__ = "market_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    platform = Column(String(50), nullable=False, index=True)
    platform_id = Column(String(255), nullable=False, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    yes_price = Column(Float)
    no_price = Column(Float)
    volume_24h = Column(Float, default=0.0)
    liquidity = Column(Float, default=0.0)
    num_traders = Column(Integer, default=0)


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(String(255), unique=True, nullable=False, index=True)
    platform = Column(String(50), nullable=False, index=True)
    platform_market_id = Column(String(255), nullable=False)
    market_title = Column(Text)
    domain = Column(String(100), nullable=False, index=True)
    model_name = Column(String(100), nullable=False, index=True)
    predicted_probability = Column(Float, nullable=False)
    market_price_at_prediction = Column(Float, nullable=False)
    edge = Column(Float, default=0.0)
    confidence = Column(Float, default=0.5)
    predicted_at = Column(DateTime, default=datetime.utcnow)
    market_close_date = Column(DateTime)
    outcome = Column(String(20), default="pending")
    resolved_at = Column(DateTime)
    brier_score = Column(Float)


class PositionRecord(Base):
    __tablename__ = "positions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    position_id = Column(String(255), unique=True, nullable=False, index=True)
    platform = Column(String(50), nullable=False)
    platform_market_id = Column(String(255), nullable=False)
    market_title = Column(Text)
    domain = Column(String(100), default="")
    side = Column(String(10), nullable=False)
    entry_price = Column(Float, nullable=False)
    current_price = Column(Float, default=0.0)
    quantity = Column(Float, nullable=False)
    cost_basis = Column(Float, nullable=False)
    current_value = Column(Float, default=0.0)
    unrealized_pnl = Column(Float, default=0.0)
    realized_pnl = Column(Float, default=0.0)
    fees_paid = Column(Float, default=0.0)
    kelly_fraction_used = Column(Float, default=0.0)
    correlation_group = Column(String(100), default="")
    opened_at = Column(DateTime, default=datetime.utcnow)
    closed_at = Column(DateTime)


class OrderRecord(Base):
    __tablename__ = "orders"

    id = Column(Integer, primary_key=True, autoincrement=True)
    order_id = Column(String(255), unique=True, nullable=False, index=True)
    platform = Column(String(50), nullable=False)
    platform_market_id = Column(String(255), nullable=False)
    market_title = Column(Text)
    side = Column(String(10), nullable=False)
    price = Column(Float, nullable=False)
    quantity = Column(Float, nullable=False)
    status = Column(String(20), default="pending")
    fill_price = Column(Float)
    fill_quantity = Column(Float, default=0.0)
    fees = Column(Float, default=0.0)
    slippage = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)
    filled_at = Column(DateTime)


_engine = None
_session_factory = None


async def get_engine():
    global _engine
    if _engine is None:
        db_url = get_section("general").get(
            "database_url", "sqlite+aiosqlite:///edgedetector.db"
        )
        _engine = create_async_engine(db_url, echo=False)
        async with _engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    return _engine


async def get_session() -> AsyncSession:
    global _session_factory
    engine = await get_engine()
    if _session_factory is None:
        _session_factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return _session_factory()


def get_sync_engine():
    """Get a synchronous engine for simple operations."""
    db_url = get_section("general").get("database_url", "sqlite+aiosqlite:///edgedetector.db")
    sync_url = db_url.replace("+aiosqlite", "")
    return create_engine(sync_url, echo=False)

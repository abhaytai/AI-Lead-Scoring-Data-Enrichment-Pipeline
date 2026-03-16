"""Database layer with SQLAlchemy ORM models."""

from __future__ import annotations

from datetime import datetime
from typing import Generator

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
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from config.settings import DATABASE_URL

engine = create_engine(DATABASE_URL, echo=False, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


class Base(DeclarativeBase):
    pass


class RawContact(Base):
    __tablename__ = "raw_contacts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    contact_id = Column(String(36), unique=True, nullable=False, index=True)
    full_name = Column(String(255), nullable=False)
    email = Column(String(255), nullable=True)
    phone = Column(String(20), nullable=False)
    city = Column(String(100), nullable=True)
    state = Column(String(100), nullable=True)
    source_channel = Column(String(50), nullable=False)
    course_interest = Column(String(100), nullable=False)
    inquiry_date = Column(DateTime, nullable=False)
    last_interaction = Column(DateTime, nullable=True)
    interaction_count = Column(Integer, default=0)
    brochure_downloaded = Column(Boolean, default=False)
    whatsapp_opted_in = Column(Boolean, default=False)
    parent_contacted = Column(Boolean, default=False)
    previous_score = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    dedup_hash = Column(String(64), nullable=True, index=True)


class EnrichedContact(Base):
    __tablename__ = "enriched_contacts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    contact_id = Column(String(36), nullable=False, index=True)
    days_since_inquiry = Column(Float)
    days_since_last_touch = Column(Float)
    interaction_velocity = Column(Float)
    channel_conversion_rate = Column(Float)
    source_quality_tier = Column(Float)
    geo_cluster_score = Column(Float)
    brochure_engagement = Column(Integer)
    whatsapp_opt_in_flag = Column(Integer)
    parent_involvement = Column(Integer)
    multi_touch_flag = Column(Integer)
    composite_engagement = Column(Float)
    weekend_inquiry = Column(Integer)
    time_of_day_bucket = Column(String(20))
    course_demand_index = Column(Float)
    institution_match = Column(String(10))
    recency_frequency_score = Column(Float)
    enriched_at = Column(DateTime, default=datetime.utcnow)


class LeadScore(Base):
    __tablename__ = "lead_scores"

    id = Column(Integer, primary_key=True, autoincrement=True)
    contact_id = Column(String(36), nullable=False, index=True)
    score = Column(Float, nullable=False)
    tier = Column(String(10), nullable=False)
    xgb_score = Column(Float)
    rf_score = Column(Float)
    lr_score = Column(Float)
    explanation = Column(Text)
    recommended_action = Column(Text)
    institution_route = Column(String(10))
    model_version = Column(String(20))
    scored_at = Column(DateTime, default=datetime.utcnow)


class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id = Column(Integer, primary_key=True, autoincrement=True)
    version = Column(String(20), nullable=False, unique=True)
    auc_roc = Column(Float)
    precision_at_20 = Column(Float)
    recall_at_40 = Column(Float)
    brier_score = Column(Float)
    model_path = Column(String(500))
    trained_at = Column(DateTime, default=datetime.utcnow)
    is_active = Column(Boolean, default=True)


class PipelineRun(Base):
    __tablename__ = "pipeline_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(36), unique=True, nullable=False, index=True)
    status = Column(String(20), default="pending")
    started_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    records_ingested = Column(Integer, default=0)
    records_scored = Column(Integer, default=0)
    error_message = Column(Text, nullable=True)


def init_db() -> None:
    """Create all tables."""
    Base.metadata.create_all(bind=engine)


def get_session() -> Generator[Session, None, None]:
    """Yield a database session with automatic cleanup."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

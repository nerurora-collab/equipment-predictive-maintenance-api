import datetime
from typing import Any, List
from sqlalchemy import String, Integer, Float, Boolean, DateTime, JSON, select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase):
    pass

class PredictionRecord(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(36), unique=True, index=True, nullable=False)
    timestamp_utc: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.datetime.now(datetime.timezone.utc)
    )
    model_version: Mapped[str] = mapped_column(String, nullable=False)
    input_json: Mapped[Any] = mapped_column(JSON, nullable=False)
    failure_probability: Mapped[float] = mapped_column(Float, nullable=False)
    is_failure_predicted: Mapped[bool] = mapped_column(Boolean, nullable=False)
    risk_tier: Mapped[str] = mapped_column(String, nullable=False)
    threshold_applied: Mapped[float] = mapped_column(Float, nullable=False)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)

def build_session_factory(database_url: str):
    engine = create_async_engine(database_url, echo=False, future=True)
    session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    return engine, session_factory

class PredictionRepository:
    def __init__(self, session_factory: async_sessionmaker):
        if session_factory is None:
            raise ValueError("session_factory is required")
        self._session_factory = session_factory

    async def add_prediction(
        self,
        *,
        request_id: str,
        model_version: str,
        input_json: dict,
        failure_probability: float,
        is_failure_predicted: bool,
        risk_tier: str,
        threshold_applied: float,
        latency_ms: float | None = None,
    ) -> PredictionRecord:
        async with self._session_factory() as session, session.begin():
            record = PredictionRecord(
                request_id=request_id,
                model_version=model_version,
                input_json=input_json,
                failure_probability=failure_probability,
                is_failure_predicted=is_failure_predicted,
                risk_tier=risk_tier,
                threshold_applied=threshold_applied,
                latency_ms=latency_ms,
            )
            session.add(record)
            await session.flush()
            return record

    async def list_predictions(self, limit: int = 20, offset: int = 0) -> List[PredictionRecord]:
        async with self._session_factory() as session:
            stmt = select(PredictionRecord).order_by(
                PredictionRecord.timestamp_utc.desc(),
                PredictionRecord.id.desc()
            ).limit(limit).offset(offset)
            result = await session.execute(stmt)
            return result.scalars().all()

async def init_db(engine):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
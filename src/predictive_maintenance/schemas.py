from datetime import datetime, timezone
from typing import Literal, Any, Optional
from uuid import UUID, uuid4
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from typing_extensions import Self
ProductType = Literal["L", "M", "H"]
RiskTier = Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]

class PredictionRequest(BaseModel):
    """
    Public API request model.
    Input uses snake_case names. Serialization aliases match the
    original AI4I dataset columns expected by the feature pipeline.
    """
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        str_strip_whitespace=True,
    )
    type: ProductType = Field(
        serialization_alias="Type",
        description="Product quality variant: Low, Medium, or High.",
    )
    air_temperature_k: float = Field(
        ge=250.0,
        le=400.0,
        serialization_alias="Air temperature [K]",
    )
    process_temperature_k: float = Field(
        ge=250.0,
        le=400.0,
        serialization_alias="Process temperature [K]",
    )
    rotational_speed_rpm: float = Field(
        ge=0.0,
        serialization_alias="Rotational speed [rpm]",
    )
    torque_nm: float = Field(
        ge=0.0,
        serialization_alias="Torque [Nm]",
    )
    tool_wear_min: float = Field(
        ge=0.0,
        serialization_alias="Tool wear [min]",
    )
    @field_validator("type", mode="before")
    @classmethod
    def normalize_product_type(cls, value: object) -> object:
        """
        Accept lowercase or mixed-case sensor values while ensuring the
        final validated value remains one of L, M, or H.
        """
        if isinstance(value, str):
            return value.strip().upper()
        return value
    @model_validator(mode="after")
    def validate_temperature_relationship(self) -> Self:
        if self.process_temperature_k < self.air_temperature_k:
            raise ValueError(
                "process_temperature_k must be greater than or equal to "
                "air_temperature_k"
            )
        # Extreme mechanical power is intentionally not rejected.
        # It may represent a genuine failure condition and should be
        # passed to the model for scoring.
        return self

class PredictionResponse(BaseModel):
    """
    Operational prediction response.
    risk_tier is assigned by the inference service because its policy
    may be model- or deployment-specific.
    """
    request_id: str | None = None

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )
    prediction_id: UUID = Field(
        default_factory=uuid4,
        description="Unique identifier for this prediction.",
    )
    timestamp_utc: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timezone-aware UTC timestamp.",
    )
    failure_probability: float = Field(
        ge=0.0,
        le=1.0,
        description="Raw model probability of machine failure.",
    )
    is_failure_predicted: bool = Field(
        description="Binary decision using threshold_applied.",
    )
    risk_tier: RiskTier = Field(
        description="Operational severity assigned by the inference service.",
    )
    threshold_applied: float = Field(
        ge=0.0,
        le=1.0,
        description="Exact threshold used for the binary decision.",
    )
    model_version: str = Field(
        min_length=1,
        description="Serialized model artifact version.",
    )
    @field_validator("timestamp_utc")
    @classmethod
    def normalize_timestamp_to_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp_utc must be timezone-aware")
        return value.astimezone(timezone.utc)
    @model_validator(mode="after")
    def validate_prediction_consistency(self) -> Self:
        expected_failure = (
            self.failure_probability >= self.threshold_applied
        )
        if self.is_failure_predicted != expected_failure:
            raise ValueError(
                "is_failure_predicted must equal the result of comparing "
                "failure_probability against threshold_applied"
            )
        return self

class PredictionAuditRecord(BaseModel):
    """
    Audit record schema returning stored DB records for GET /predictions.
    Uses from_attributes=True to serialize directly from SQLAlchemy ORM instances.
    """
    request_id: str
    timestamp_utc: datetime
    input_json: dict[str, Any]
    latency_ms: Optional[float]
    model_version: str
    failure_probability: float
    is_failure_predicted: bool
    risk_tier: str
    threshold_applied: float
    model_config = ConfigDict(from_attributes=True)
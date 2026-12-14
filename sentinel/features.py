from datetime import datetime, timezone
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

TYPES = ("card", "transfer", "withdrawal")
MERCHANTS = ("grocery", "retail", "travel", "digital", "services", "other")
COUNTRIES = ("IN", "US", "GB", "SG", "AE", "OTHER")
NUMERIC = ("log_amount", "hour_sin", "hour_cos", "device_risk", "ip_risk")
WATCHED_FEATURES = {"amount": 0, "device_risk": 3, "ip_risk": 4}
CATEGORIES = (("transaction_type", TYPES), ("merchant_category", MERCHANTS), ("country", COUNTRIES))
FEATURES = NUMERIC + tuple(f"{key}={value}" for key, values in CATEGORIES for value in values)


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    amount: float = Field(gt=0, le=10_000_000, description="Amount in INR")
    timestamp: datetime
    transaction_type: Literal["card", "transfer", "withdrawal"]
    merchant_category: Literal["grocery", "retail", "travel", "digital", "services", "other"]
    country: Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")]
    device_risk: float = Field(ge=0, le=1)
    ip_risk: float = Field(ge=0, le=1)

    @field_validator("timestamp")
    @classmethod
    def utc_timestamp(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("Timestamp must include a UTC offset")
        return value.astimezone(timezone.utc)


def compact(row):
    hour = row.timestamp.hour + row.timestamp.minute / 60
    angle = hour * np.pi / 12
    country = row.country if row.country in COUNTRIES else "OTHER"
    return [
        np.log1p(row.amount), np.sin(angle), np.cos(angle), row.device_risk, row.ip_risk,
        TYPES.index(row.transaction_type), MERCHANTS.index(row.merchant_category), COUNTRIES.index(country),
    ]


def encode(compact_rows):
    rows = np.asarray(compact_rows, dtype=np.float32)
    categorical = [
        rows[:, index, None] == np.arange(len(values))[None, :]
        for index, (_, values) in enumerate(CATEGORIES, start=len(NUMERIC))
    ]
    return np.column_stack([rows[:, :len(NUMERIC)], *categorical]).astype(np.float32)

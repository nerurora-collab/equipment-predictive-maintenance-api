import numpy as np
import pandas as pd
import re
from sklearn.base import BaseEstimator, TransformerMixin
import logging

logger = logging.getLogger(__name__)

def clean_feature_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cleaned_cols = [re.sub(r"[^A-Za-z0-9_]+", "_", str(c)).strip("_") for c in df.columns]
    if len(set(cleaned_cols)) != len(cleaned_cols):
        duplicates = [col for col in cleaned_cols if cleaned_cols.count(col) > 1]
        raise ValueError(f"Column name collisions detected after cleaning: {duplicates}")
    df.columns = cleaned_cols
    return df

class MaintenanceFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        torque_col: str = "Torque [Nm]",
        rpm_col: str = "Rotational speed [rpm]",
        process_temp_col: str = "Process temperature [K]",
        air_temp_col: str = "Air temperature [K]",
    ) -> None:
        self.torque_col = torque_col
        self.rpm_col = rpm_col
        self.process_temp_col = process_temp_col
        self.air_temp_col = air_temp_col

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "MaintenanceFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()

        required_cols = {self.torque_col, self.rpm_col, self.process_temp_col, self.air_temp_col}
        missing_cols = required_cols - set(X_out.columns)
        if missing_cols:
            raise ValueError(f"Missing required input columns in transform(): {sorted(missing_cols)}")
        omega_rad_s = X_out[self.rpm_col] * (2.0 * np.pi / 60.0)
        X_out["power_w"] = X_out[self.torque_col] * omega_rad_s
        X_out["temp_diff_k"] = X_out[self.process_temp_col] - X_out[self.air_temp_col]

        if (X_out["temp_diff_k"] < 0).any():
            logger.warning("Negative temperature differentials detected in input data.")
        return X_out
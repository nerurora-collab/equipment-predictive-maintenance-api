import numpy as np
import pandas as pd
import re
from sklearn.base import BaseEstimator, TransformerMixin

def clean_feature_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"[^A-Za-z0-9_]+", "_", str(c)).strip("_") for c in df.columns]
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

        omega_rad_s = X_out[self.rpm_col] * (2.0 * np.pi / 60.0)
        X_out["power_w"] = X_out[self.torque_col] * omega_rad_s
        X_out["temp_diff_k"] = X_out[self.process_temp_col] - X_out[self.air_temp_col]

        return X_out

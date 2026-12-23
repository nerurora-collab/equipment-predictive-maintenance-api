import pytest
import numpy as np
import pandas as pd
from sklearn.base import clone
import logging
from predictive_maintenance.ml.features import MaintenanceFeatureEngineer, clean_feature_names

@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "Torque [Nm]": [50, 75],
        "Rotational speed [rpm]": [1500, 0],  # test zero rpm edge case
        "Process temperature [K]": [350, 320],
        "Air temperature [K]": [300, 330],  # second row will produce negative temp_diff_k
    })

def test_input_immutability(sample_data):
    mfe = MaintenanceFeatureEngineer()
    original = sample_data.copy()
    _ = mfe.transform(sample_data)
    pd.testing.assert_frame_equal(sample_data, original, check_dtype=True)  # input unchanged

@pytest.mark.parametrize("row_idx", [0, 1])
def test_single_row_and_batch_parity(sample_data, row_idx):
    mfe = MaintenanceFeatureEngineer()
    single_row = sample_data.iloc[[row_idx]]
    result_single = mfe.transform(single_row)
    result_batch = mfe.transform(sample_data)
    pd.testing.assert_series_equal(result_single.iloc[0], result_batch.iloc[row_idx], check_names=False)
    rpm = single_row["Rotational speed [rpm]"].iloc[0]
    torque = single_row["Torque [Nm]"].iloc[0]
    process_temp = single_row["Process temperature [K]"].iloc[0]
    air_temp = single_row["Air temperature [K]"].iloc[0]
    omega_rad_s = rpm * (2.0 * np.pi / 60.0)
    expected_power = torque * omega_rad_s
    expected_temp_diff = process_temp - air_temp
    assert np.isclose(result_single["power_w"].iloc[0], expected_power)
    assert np.isclose(result_single["temp_diff_k"].iloc[0], expected_temp_diff)

def test_clone_and_fit_returns_self(sample_data):
    mfe = MaintenanceFeatureEngineer()
    mfe_clone = clone(mfe)
    assert mfe_clone is not mfe
    result = mfe_clone.fit(sample_data)
    assert result is mfe_clone

def test_negative_temp_diff_logging(sample_data, caplog):
    mfe = MaintenanceFeatureEngineer()
    with caplog.at_level(logging.WARNING):
        result = mfe.transform(sample_data)
        negative_exists = (result["temp_diff_k"] < 0).any()
        assert negative_exists
        assert any("Negative temperature differentials detected" in rec.message for rec in caplog.records)

def test_missing_columns_raises():
    mfe = MaintenanceFeatureEngineer()
    data = pd.DataFrame({
        "Rotational speed [rpm]": [1000],
        "Process temperature [K]": [350],
        "Air temperature [K]": [300],
    })
    with pytest.raises(ValueError) as e:
        mfe.transform(data)
    assert "Missing required input columns" in str(e.value)


def test_clean_feature_names_basic():
    df = pd.DataFrame({
        "Air temperature [K]": [300],
        "Process.temperature(K)": [350],
        "Torque (Nm)": [50],
        "Rotational-speed[rpm]": [1500],
    })
    cleaned_df = clean_feature_names(df)
    expected_columns = [
        "Air_temperature_K",
        "Process_temperature_K",
        "Torque_Nm",
        "Rotational_speed_rpm",
    ]
    assert list(cleaned_df.columns) == expected_columns


def test_clean_feature_names_duplicate_columns_raises():
    df = pd.DataFrame({
        "A+B": [1],
        "A B": [2],  # Both clean to "A_B", causing collision
    })
    with pytest.raises(ValueError) as e:
        clean_feature_names(df)
    assert "Column name collisions detected" in str(e.value)
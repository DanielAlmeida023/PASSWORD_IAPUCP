import numpy as np
import pandas as pd

from local_kernel import interpolate_gfs, predict_local, three_hour_fields


def test_three_hour_changes_ignore_missing_and_future_hours():
    times = np.array(["2024063022", "2024070100", "2024070101", "2024070102"])
    x = np.array([3, 5, 7, 1000], dtype=np.float32)
    _, change1, change2 = three_hour_fields(x, times)
    np.testing.assert_array_equal(change1[:3], [0, 0, 2])
    np.testing.assert_array_equal(change2[:3], [0, 2, 0])


def test_interpolation_with_descending_gfs_latitude():
    x = np.arange(4, dtype=np.float32).reshape(1, 2, 2, 1)
    out = interpolate_gfs(x, np.array([1, 0.5, 0]), np.array([0.5]))
    np.testing.assert_allclose(out.ravel(), [2.5, 1.5, 0.5])


def test_forecast_is_independent_of_other_evaluation_weather():
    rng = np.random.default_rng(3)
    times = pd.date_range("2024-02-28", periods=72, freq="h").strftime("%Y%m%d%H").to_numpy()
    x = rng.normal(size=(72, 4, 4, 4)).astype(np.float32)
    y = rng.normal(size=(48, 8, 4, 4)).astype(np.float32)
    static = dict(wrf_lats=np.linspace(0, 3, 8), gfs_lats=np.arange(3, -1, -1),
                  wrf_lons=np.arange(4), gfs_lons=np.arange(4))
    train = np.arange(len(times)) < len(y)
    valid = np.isin(np.arange(len(times)), [48, 51, 60])
    expected = predict_local(three_hour_fields(x, times), y, times, train, valid, static,
                             seasonal=True, calibrate=True)
    x[52:] += 20
    actual = predict_local(three_hour_fields(x, times), y, times, train, valid, static,
                           seasonal=True, calibrate=True)
    np.testing.assert_allclose(expected[:2], actual[:2], atol=1e-5)


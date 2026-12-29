import numpy as np
import pandas as pd

import storm


def sample(hours=200):
    index = pd.date_range("2015-01-01", periods=hours, freq="h")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({n: rng.normal(size=hours) for n in ["dst", "bz", "by", "b", "speed", "density", "pressure"]}, index=index)
    frame["vbs"] = np.maximum(-frame.bz, 0)
    return frame


def test_features_never_use_later_hours():
    frame = sample()
    before = storm.tabular(frame).iloc[:100]
    changed = frame.copy()
    changed.iloc[100:] = 1e6
    pd.testing.assert_frame_equal(before, storm.tabular(changed).iloc[:100])


def test_missing_values_become_nan(tmp_path):
    row = ["0"] * 55
    row[0], row[1], row[2] = "2015", "1", "0"
    row[16], row[24], row[40] = "999.9", "9999.", "-18"
    path = tmp_path / "omni.dat"
    path.write_text(" ".join(row) + "\n")
    frame = storm.parse(path)
    assert np.isnan(frame.bz.iloc[0]) and np.isnan(frame.speed.iloc[0]) and frame.dst.iloc[0] == -18


def test_physics_model_recovers_when_quiet_and_drops_when_driven():
    dst, pressure = np.array([-100.0, -20.0]), np.array([2.0, 2.0])
    out = storm.obrien_mcpherron(dst, np.array([0.0, 10.0]), pressure, 6)
    assert out[0, -1] > -100 and out[1, -1] < -20


def test_onset_scores_count_quiet_hours_only():
    now = np.array([-10.0, -10.0, -80.0])
    future = np.array([[-60.0], [-20.0], [-90.0]])
    scores = storm.onset_scores(future, now, future)
    assert scores["caught"] == 1 and scores["missed"] == 0 and scores["tss"] == 1.0


def test_warning_level_makes_a_cautious_model_useful():
    now = np.zeros(4)
    future = np.array([[-80.0], [-60.0], [-10.0], [-5.0]])
    cautious = future / 2
    assert storm.onset_scores(cautious, now, future)["tss"] == 0
    assert storm.onset_scores(cautious, now, future, storm.best_level(cautious, now, future))["tss"] == 1

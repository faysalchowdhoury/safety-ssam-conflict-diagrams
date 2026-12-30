import numpy as np
import pandas as pd
import pytest

from ssam.benchmark import simulate
from ssam.classify import CROSSING, LANE_CHANGE, REAR_END, classify, classify_by_angle
from ssam.hotspots import COUNTERMEASURES, grid_bins, prioritise, severity_weight, zone_of
from ssam.io import FT, load_conflicts, load_ngsim
from ssam.surrogate import detect_conflicts, ttc_obb


def ttc(p1, h1, s1, p2, h2, s2, length=4.0, width=2.0):
    a = lambda v: np.array([v], float)
    one = lambda v: np.array([v], float)
    return ttc_obb(a(p1), a(h1), a(h1) * s1, one(length), one(width),
                   a(p2), a(h2), a(h2) * s2, one(length), one(width))[0]


def test_ttc_rear_end_is_gap_over_closing_speed():
    # centres 24 m apart, 4 m vehicles -> 20 m gap, closing at 10 m/s
    assert ttc((0, 0), (1, 0), 20, (24, 0), (1, 0), 10) == pytest.approx(2.0)


def test_ttc_right_angle():
    # A's nose reaches B's near side after (20 - 2 - 1) / 10 s; B arrives together
    assert ttc((-20, 0), (1, 0), 10, (0, -20), (0, 1), 10) == pytest.approx(1.7)


def test_ttc_no_collision_course():
    assert np.isinf(ttc((0, 0), (1, 0), 10, (0, 5), (1, 0), 10))  # parallel lanes
    assert np.isinf(ttc((0, 0), (1, 0), 10, (30, 0), (1, 0), 15))  # leader pulling away


@pytest.mark.parametrize("angle,expected", [(0, REAR_END), (29, REAR_END), (30, LANE_CHANGE),
                                            (85, LANE_CHANGE), (86, CROSSING), (180, CROSSING), (-10, REAR_END)])
def test_angle_rules(angle, expected):
    assert classify_by_angle(angle) == expected


def test_lane_information_overrides_small_angles_only():
    assert classify(5, changed_lane=True) == LANE_CHANGE
    assert classify(45, same_lane=True) == REAR_END
    assert classify(150, changed_lane=True) == CROSSING


def ngsim_rows(vid, x0, y0, vx, vy, n=50):
    """Constant-velocity vehicle in NGSIM units (feet, front-centre, 10 Hz)."""
    t = np.arange(n) / 10
    return pd.DataFrame({"Vehicle_ID": vid, "Frame_ID": np.arange(n), "Global_Time": 10**12 + np.arange(n) * 100,
                         "Local_X": x0 + vx * t, "Local_Y": y0 + vy * t, "v_Length": 14.0, "v_Width": 6.0,
                         "v_Vel": np.hypot(vx, vy), "Lane_ID": 2})


def test_loader_converts_units_and_centres_vehicle(tmp_path):
    ngsim_rows(1, 0, 0, 0, 30).to_csv(tmp_path / "a.csv", index=False)
    tr = load_ngsim(tmp_path / "a.csv")
    assert tr["speed"].iloc[0] == pytest.approx(30 * FT)
    assert tr["y"].iloc[0] == pytest.approx(-7 * FT)


def test_reused_vehicle_id_becomes_two_tracks(tmp_path):
    later = ngsim_rows(1, 0, 0, 0, 30)
    later["Global_Time"] += 60_000
    pd.concat([ngsim_rows(1, 0, 0, 0, 30), later]).to_csv(tmp_path / "a.csv", index=False)
    assert load_ngsim(tmp_path / "a.csv")["track"].nunique() == 2


def test_closing_follower_is_a_rear_end_conflict(tmp_path):
    # 1.5 s of data: the follower closes to TTC ~0.4 s without touching
    pd.concat([ngsim_rows(1, 0, 0, 0, 50, n=15), ngsim_rows(2, 0, 60, 0, 25, n=15)]).to_csv(
        tmp_path / "a.csv", index=False)
    ev = detect_conflicts(load_ngsim(tmp_path / "a.csv"))
    assert len(ev) == 1
    assert ev["conflict_type"].iloc[0] == REAR_END
    assert ev["ttc"].iloc[0] == pytest.approx((60 - 14 - 25 * 1.4) / 25, abs=0.05)
    assert bool(ev["is_conflict"].iloc[0])


def test_overlapping_vehicles_are_excluded_and_counted(tmp_path):
    pd.concat([ngsim_rows(1, 0, 0, 0, 50), ngsim_rows(2, 0, 60, 0, 25)]).to_csv(tmp_path / "a.csv", index=False)
    ev = detect_conflicts(load_ngsim(tmp_path / "a.csv"))
    assert len(ev) == 0
    assert ev.attrs["n_overlap_excluded"] == 1


def test_braking_crossing_near_miss_has_ttc_and_pet(tmp_path):
    # A crosses eastbound; B heads north on a collision course, brakes at 2 s, then creeps through
    a = ngsim_rows(1, -90, 0, 30, 0, 80)
    b = ngsim_rows(2, 0, -102, 0, 30, 80)
    v = np.clip(30 - 20 * (np.arange(80) / 10 - 2.0), 10, 30)
    b["v_Vel"] = v
    b["Local_Y"] = -102 + np.concatenate([[0], np.cumsum(v[1:] * 0.1)])
    pd.concat([a, b]).to_csv(tmp_path / "a.csv", index=False)
    ev = detect_conflicts(load_ngsim(tmp_path / "a.csv"))
    assert ev["conflict_type"].tolist() == [CROSSING]
    assert ev["ttc"].iloc[0] <= 1.5
    assert 0 < ev["pet"].iloc[0] <= 5.0
    assert bool(ev["is_conflict"].iloc[0])


def test_conflict_records_input(tmp_path):
    pd.DataFrame({"TTC": [0.8], "PET": [1.0], "x": [1], "y": [2], "angle": [170]}).to_csv(
        tmp_path / "c.csv", index=False)
    assert load_conflicts(tmp_path / "c.csv")["conflict_type"].iloc[0] == CROSSING


def test_binning_zones_and_ranking():
    c = pd.DataFrame({"x": [1, 1.5, 0, 0], "y": [-30 * FT, -9, -100, 80], "ttc": [0.4, 1.2, 1.4, 1.4],
                      "conflict_type": [REAR_END] * 4})
    assert severity_weight(c["ttc"]).tolist() == [3, 1, 1, 1]
    assert grid_bins(c)["n"].sum() == 4
    assert zone_of(5, 5) == "Box NE quadrant"
    assert zone_of(0, -100) == "South leg, upstream"
    r = prioritise(c)
    assert r["conflicts"].sum() == 4
    assert np.allclose(r["est_remaining"] + r["est_removed"], r["conflicts"], atol=0.11)
    assert all(0 < cm["reduction"] < 1 for cm in COUNTERMEASURES.values())


def test_synthetic_benchmark_is_reproducible():
    a, b = simulate(seed=3, duration=40), simulate(seed=3, duration=40)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(simulate(seed=4, duration=40))

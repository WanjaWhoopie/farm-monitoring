"""Pen budget = share of pig-time (every box counts once), not an average of per-track shares."""
import pandas as pd
import pytest

from custom_models import vision_model as vm


def test_budget_is_share_of_boxes_and_sums_to_one():
    b = vm._pen_budget(pd.Series(["sleep"] * 6 + ["eat"] * 3 + ["walk"]))
    assert b["sleep"] == pytest.approx(0.6) and b["eat"] == pytest.approx(0.3) and b["walk"] == pytest.approx(0.1)
    assert sum(b.values()) == pytest.approx(1.0) and list(b) == vm._behaviour.REPORTING_ORDER


def test_fragmented_tracks_do_not_outvote_a_whole_pig():
    # one pig tracked for 90 samples, asleep; the tracker lost another pig 9 times so it appears as
    # 9 one-sample tracks, all walking. Pig-time is 90% sleep. A per-track average would say 10%.
    df = pd.DataFrame({"track_id": [0] * 90 + list(range(1, 10)), "behaviour": ["sleep"] * 90 + ["walk"] * 9})
    assert vm._pen_budget(df["behaviour"])["sleep"] == pytest.approx(90 / 99)
    per_track = pd.crosstab(df.track_id, df.behaviour)
    per_track = per_track.div(per_track.sum(1), axis=0).mean()
    assert per_track["sleep"] == pytest.approx(0.1)   # the method this replaced


def test_missing_classes_are_zero_not_absent():
    assert vm._pen_budget(pd.Series(["eat", "eat"]))["drink"] == 0.0

"""The detector threshold: 0.25 by default, settable with an environment variable, never silently wrong."""
import pytest

from custom_models import _detector


def test_default_threshold_is_the_validated_0_25(monkeypatch):
    monkeypatch.delenv("PIGSENSE_DETECTOR_CONF", raising=False)
    assert _detector.default_conf() == 0.25


def test_threshold_can_be_set_to_the_edge_impulse_value(monkeypatch):
    monkeypatch.setenv("PIGSENSE_DETECTOR_CONF", "0.8")
    assert _detector.default_conf() == 0.8


@pytest.mark.parametrize("bad", ["abc", "0", "1", "-0.2", "5"])
def test_bad_threshold_is_rejected_not_ignored(monkeypatch, bad):
    monkeypatch.setenv("PIGSENSE_DETECTOR_CONF", bad)
    with pytest.raises(ValueError, match="PIGSENSE_DETECTOR_CONF"):
        _detector.default_conf()

"""Event record: byte-for-byte agreement with farm-monitoring's encoder, plus the message."""
import json
from pathlib import Path

import pytest

from custom_models import _event_record as er

VECTORS = json.loads((Path(__file__).parent / "fixtures" / "event_record_vectors.json").read_text())["vectors"]


@pytest.mark.parametrize("vec", VECTORS, ids=[f"vector{i}" for i in range(len(VECTORS))])
def test_encoder_matches_the_reference_byte_for_byte(vec):
    assert er.encode_binary(vec["record"]).hex() == vec["hex"]


@pytest.mark.parametrize("vec", VECTORS, ids=[f"vector{i}" for i in range(len(VECTORS))])
def test_decoder_reads_what_the_reference_wrote(vec):
    d = er.decode_binary(bytes.fromhex(vec["hex"]))
    r = vec["record"]
    assert d["pen"] == r["pen"] and d["t"] == r["t"] and d["severity"] == r["severity"]
    assert d["flags"] == [f for f in er.RULE_BITS if f in r["flags"]]


def test_corrupted_byte_is_rejected_by_the_crc():
    b = bytearray(bytes.fromhex(VECTORS[0]["hex"]))
    b[7] ^= 0xFF
    with pytest.raises(ValueError, match="CRC"):
        er.decode_binary(bytes(b))
    with pytest.raises(ValueError, match="24"):
        er.decode_binary(b"short")


def test_out_of_range_values_are_clamped_not_fatal():
    rec = {**VECTORS[-1]["record"], "pigs_seen": 99, "motion_px_s": 99999,
           "audio": {"calls": 999, "neg_valence": 2.0}}
    d = er.decode_binary(er.encode_binary(rec))
    assert d["pigs_seen"] == 25.5 and d["audio"]["calls"] == 255 and d["audio"]["neg_valence"] == 1.0


def test_pen_number():
    assert er.pen_number("Pen 01") == 1 and er.pen_number("Barn 12") == 12
    assert er.pen_number("Test E") == er.pen_number("Test E") and 0 <= er.pen_number("Test E") <= 255


FULL = {"bucket": 5_987_702, "hour": 17, "pigs_seen": 8.0, "motion_px_s": 6.5, "sleep": 0.03, "investigating": 0.39,
        "eat": 0.27, "standing": 0.16, "lying": 0.04, "walk": 0.02, "drink": 0.09, "calls": 1, "neg_valence": 0.099}


def test_summary_from_a_fused_window_round_trips():
    s = er.build_summary("Pen 02", FULL, {"count": True}, 3, True)
    assert s["binary_bytes"] == 24 and s["record"]["flags"] == ["count"] and s["delivery"] == "send at once"
    d = er.decode_binary(bytes.fromhex(s["binary_hex"]))
    assert d["pen"] == 2 and d["severity"] == 3 and d["flags"] == ["count"] and d["audio"]["calls"] == 1
    assert d["t"] == 5_987_702 * 300 and d["pigs_seen"] == 8.0


def test_message_is_plain_ascii_short_and_says_what_it_knows():
    s = er.build_summary("Pen 02", FULL, {"count": True}, 3, True)
    m = s["message"]
    assert m.isascii() and len(m) < 320 and "URGENT" in m and "fewer pigs seen than expected" in m.lower()
    assert "Pigs seen: 8." in m and "investigating 39%" in m and "1 call(s), 10% negative" in m and "check the pen" in m


def test_missing_modalities_are_stated_not_shown_as_zeros():
    video_only = {k: v for k, v in FULL.items() if k not in ("calls", "neg_valence")}
    m = er.build_summary("Pen 02", video_only, {}, 0, False)["message"]
    assert "No audio this window." in m and "Rules not checked yet" in m
    audio_only = {"bucket": 5, "hour": 1, "calls": 4, "neg_valence": 0.5}
    s = er.build_summary("Pen 02", audio_only, {}, 0, True)
    assert "Pigs seen" not in s["message"] and "Activity" not in s["message"]
    assert s["record"]["budget"] is None and s["record"]["pigs_seen"] is None
    assert er.decode_binary(bytes.fromhex(s["binary_hex"]))["audio"]["calls"] == 4


def test_non_ascii_pen_names_cannot_break_an_sms():
    assert er.build_summary("Pen éè", FULL, {}, 0, True)["message"].isascii()

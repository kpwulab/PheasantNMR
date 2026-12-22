"""auto-HDX: the end of the series is detected from the times (a long gap after the last spectrum)"""
from pheasant_nmr import hdx


def test_even_spacing_keeps_all():
    k, d = hdx.detect_end([i * 900.0 for i in range(20)])
    assert k == 20 and d["gap_min"] is None


def test_growing_schedule_keeps_all():
    t, e = 0.0, []
    for i in range(12):
        t += 300.0 * 2 ** (i // 3)           # 5, 10, 20, 40 min steps
        e.append(t)
    assert hdx.detect_end(e)[0] == 12


def test_long_gap_ends_the_series():
    e = [i * 900.0 for i in range(30)] + [30 * 900.0 + 3 * 86400 + i * 900.0 for i in range(5)]
    k, d = hdx.detect_end(e)
    assert k == 30 and d["gap_min"] > 4000 and abs(d["spacing_min"] - 15) < 1e-6


def test_gap_of_less_than_an_hour_is_not_an_end():
    e = [i * 120.0 for i in range(10)] + [10 * 120.0 + 2400 + i * 120.0 for i in range(5)]
    assert hdx.detect_end(e)[0] == 15

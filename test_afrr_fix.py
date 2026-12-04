import pandas as pd

from afrr_fix import COPY, fix_afrr


def test_copy_covers_the_changed_hours():
    old = pd.read_csv(COPY)
    assert len(old) == 4705 and old["TimeUTC"].is_unique and (old["PriceArea"] == "DK1").all()
    assert old["TimeUTC"].min() == "2025-07-04T22:00:00" and old["TimeUTC"].max() == "2026-01-16T22:00:00"


def test_only_dk1_in_the_copy_changes():
    row = pd.read_csv(COPY).dropna(subset=["UpPriceEUR"]).iloc[100]
    d = pd.DataFrame({"TimeUTC": [row["TimeUTC"], row["TimeUTC"], "2026-06-01T10:00:00"],
                      "PriceArea": ["DK1", "DK2", "DK1"], "UpPriceEUR": [999.0, 999.0, 5.0]})
    out = fix_afrr(d)
    assert out["UpPriceEUR"].tolist() == [row["UpPriceEUR"], 999.0, 5.0]
    assert d["UpPriceEUR"].tolist() == [999.0, 999.0, 5.0]  # input left alone


def test_nothing_to_do_outside_the_window():
    d = pd.DataFrame({"TimeUTC": ["2026-06-01T10:00:00"], "PriceArea": ["DK1"], "UpPriceEUR": [5.0]})
    assert fix_afrr(d) is d

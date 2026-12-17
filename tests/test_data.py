import datetime as dt

import pandas as pd
import pytest

from src import data


def frame(dates, value=4.0):
    idx = pd.DatetimeIndex(pd.to_datetime(dates), name="date")
    return pd.DataFrame({s: value for s in data.SERIES}, index=idx)


class FakeFred:
    def __init__(self, *frames):
        self.frames = list(frames)
        self.calls = []

    def __call__(self, start):
        self.calls.append(start)
        result = self.frames.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


T0 = dt.datetime(2026, 12, 15, 9, 0)


def test_first_load_fetches_history_and_caches_it(tmp_path):
    db = tmp_path / "t.db"
    fred = FakeFred(frame(["2026-12-11", "2026-12-14"]))
    df = data.load_treasury_data(db, fetch=fred, now=T0)
    assert fred.calls == [data.HISTORY_START]
    assert len(df) == 2
    assert list(df.columns) == list(data.SERIES)


def test_does_not_refetch_within_refresh_interval(tmp_path):
    db = tmp_path / "t.db"
    fred = FakeFred(frame(["2026-12-14"]))
    data.load_treasury_data(db, fetch=fred, now=T0)
    data.load_treasury_data(db, fetch=fred, now=T0 + dt.timedelta(hours=1))
    assert len(fred.calls) == 1


def test_incremental_update_and_overlap_is_upserted(tmp_path):
    db = tmp_path / "t.db"
    fred = FakeFred(
        frame(["2026-12-11", "2026-12-14"]),
        frame(["2026-12-14", "2026-12-15"], value=5.0),  # overlapping day must not crash
    )
    data.load_treasury_data(db, fetch=fred, now=T0)
    df = data.load_treasury_data(db, fetch=fred, now=T0 + dt.timedelta(days=1))
    assert fred.calls[1] == dt.date(2026, 12, 15)
    assert len(df) == 3
    assert df.loc["2026-12-14", "DGS10"] == 5.0


def test_fred_outage_falls_back_to_cache(tmp_path):
    db = tmp_path / "t.db"
    fred = FakeFred(frame(["2026-12-14"]), ConnectionError("down"))
    data.load_treasury_data(db, fetch=fred, now=T0)
    df = data.load_treasury_data(db, fetch=fred, now=T0 + dt.timedelta(days=1))
    assert len(df) == 1


def test_fred_outage_with_empty_cache_raises(tmp_path):
    with pytest.raises(RuntimeError, match="FRED"):
        data.load_treasury_data(tmp_path / "t.db", fetch=FakeFred(ConnectionError("down")), now=T0)

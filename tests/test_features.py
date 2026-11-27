"""Unit tests for the SQL window features (tiny hand-built data, no download needed)."""
import numpy as np
import pandas as pd
import pytest

from fraud_detection import config, features


def make_tx(rows):
    base = dict(cc_num=1111, merchant="fraud_A", category="grocery_pos", gender="F",
                street="x", city="x", state="x", zip=1, lat=40.0, long=-74.0, city_pop=1000,
                job="x", dob="1980-01-01", merch_lat=40.0, merch_long=-74.0,
                first="a", last="b", unix_time=0, is_fraud=0)
    out = []
    for i, r in enumerate(rows):
        d = {**base, **r}
        d["trans_num"] = f"t{i}"
        out.append(d)
    return pd.DataFrame(out)


@pytest.fixture
def card_history():
    return make_tx([
        {"trans_date_trans_time": "2020-01-01 10:00:00", "amt": 10.0},
        {"trans_date_trans_time": "2020-01-01 10:30:00", "amt": 20.0},
        {"trans_date_trans_time": "2020-01-01 12:00:00", "amt": 30.0},
        {"trans_date_trans_time": "2020-01-03 12:00:00", "amt": 300.0},
        # a different card at the same time must not leak into card 1111's windows
        {"trans_date_trans_time": "2020-01-01 10:15:00", "amt": 999.0, "cc_num": 2222},
    ])


def card(df, cc="1111"):
    return df[df.card_id == cc].sort_values("ts").reset_index(drop=True)


def test_velocity_counts(card_history):
    df = card(features.sql_features(card_history))
    assert df["card_tx_1h"].tolist() == [1, 2, 1, 1]
    assert df["card_tx_24h"].tolist() == [1, 2, 3, 1]
    assert df["card_tx_7d"].tolist() == [1, 2, 3, 4]
    assert df["card_amt_24h"].tolist() == [10.0, 30.0, 60.0, 300.0]


def test_time_since_last(card_history):
    df = card(features.sql_features(card_history))
    assert df.loc[1, "secs_since_last_tx"] == 30 * 60
    assert df.loc[2, "secs_since_last_tx"] == 90 * 60
    assert df.loc[0, "secs_since_last_tx"] == 7 * 86400  # no history -> sentinel


def test_card_baseline_uses_only_past(card_history):
    df = card(features.sql_features(card_history))
    assert df.loc[0, "card_n_prior"] == 0
    assert df.loc[0, "amt_to_card_avg"] == 1.0           # no history -> neutral ratio
    assert df.loc[3, "amt_to_card_avg"] == pytest.approx(300.0 / 20.0)


def test_merchant_fraud_rate_respects_label_delay():
    tx = make_tx([
        {"trans_date_trans_time": "2020-01-01 00:00:00", "amt": 5.0, "is_fraud": 1},
        {"trans_date_trans_time": "2020-01-03 00:00:00", "amt": 5.0},   # 2 days later
        {"trans_date_trans_time": "2020-01-10 00:00:00", "amt": 5.0},   # 9 days later
    ])
    df = features.sql_features(tx, label_delay_days=7).sort_values("ts").reset_index(drop=True)
    prior = 1.0 / 200.0
    assert df.loc[0, "merchant_fraud_rate"] == pytest.approx(prior)
    assert df.loc[1, "merchant_fraud_rate"] == pytest.approx(prior)          # label not yet known
    # on Jan 10 both earlier rows are >= 7 days old: 1 fraud out of 2 labelled
    assert df.loc[2, "merchant_fraud_rate"] == pytest.approx((1 + 1.0) / (2 + 200.0))


def test_no_future_leakage():
    """Appending future rows must not change features of earlier rows."""
    rng = np.random.default_rng(0)
    n = 200
    times = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 30 * 86400, n)), "s")
    tx = make_tx([{"trans_date_trans_time": str(t), "amt": float(a),
                   "cc_num": int(c), "merchant": f"m{m}", "is_fraud": int(f)}
                  for t, a, c, m, f in zip(times, rng.uniform(1, 500, n), rng.integers(0, 5, n),
                                           rng.integers(0, 4, n), rng.random(n) < 0.1)])
    cutoff = 150
    full = features.sql_features(tx).set_index("trans_num")
    past = features.sql_features(tx.iloc[:cutoff]).set_index("trans_num")
    cols = [c for c in past.columns if c not in ("ts",)]
    pd.testing.assert_frame_equal(full.loc[past.index, cols], past[cols], check_dtype=False)


def test_python_features_and_split(card_history):
    df = features.add_python_features(features.sql_features(card_history))
    assert set(config.FEATURES).issubset(df.columns)
    assert not df[config.FEATURES].isna().any().any()
    dev, hold = features.time_split(df, holdout_fraction=0.4)
    assert dev.ts.max() < hold.ts.min()

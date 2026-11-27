-- =============================================================================
-- Velocity & merchant feature engineering with SQL window functions (DuckDB)
--
-- Input : a table/view named `transactions` with the raw Sparkov columns.
-- Output: one row per transaction with point-in-time features.
--
-- Leakage rules
--   * ROWS-based windows break timestamp ties with trans_num so results are
--     deterministic; RANGE windows treat same-second transactions as peers.
--   * Every window looks only at the PAST for the same card / merchant /
--     category (frames end at CURRENT ROW or 1 PRECEDING).
--   * Label-based features (merchant fraud rate) only use labels that are at
--     least `LABEL_DELAY` old, to mimic chargebacks arriving days later.
--     The placeholder {label_delay_days} is filled in by Python.
-- =============================================================================

WITH tx AS (
    SELECT
        trans_num,
        CAST(cc_num AS VARCHAR)                         AS card_id,
        merchant,
        category,
        CAST(amt AS DOUBLE)                             AS amt,
        gender,
        CAST(city_pop AS DOUBLE)                        AS city_pop,
        CAST(lat AS DOUBLE)                             AS lat,
        CAST(long AS DOUBLE)                            AS lon,
        CAST(merch_lat AS DOUBLE)                       AS merch_lat,
        CAST(merch_long AS DOUBLE)                      AS merch_lon,
        CAST(dob AS DATE)                               AS dob,
        CAST(trans_date_trans_time AS TIMESTAMP)        AS ts,
        CAST(is_fraud AS INTEGER)                       AS is_fraud
    FROM transactions
),

-- ---------------------------------------------------------------------------
-- 1. Card velocity: how fast / how much is this card spending right now?
-- ---------------------------------------------------------------------------
card_velocity AS (
    SELECT
        *,
        epoch(ts) - epoch(LAG(ts) OVER w_card)          AS secs_since_last_tx,

        COUNT(*) OVER (PARTITION BY card_id ORDER BY ts
            RANGE BETWEEN INTERVAL 1 HOUR  PRECEDING AND CURRENT ROW) AS card_tx_1h,
        COUNT(*) OVER (PARTITION BY card_id ORDER BY ts
            RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND CURRENT ROW) AS card_tx_24h,
        COUNT(*) OVER (PARTITION BY card_id ORDER BY ts
            RANGE BETWEEN INTERVAL 7 DAY   PRECEDING AND CURRENT ROW) AS card_tx_7d,

        SUM(amt) OVER (PARTITION BY card_id ORDER BY ts
            RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND CURRENT ROW) AS card_amt_24h,

        -- same card, same category, last 24h (bursts of e.g. online shopping)
        COUNT(*) OVER (PARTITION BY card_id, category ORDER BY ts
            RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND CURRENT ROW) AS card_cat_tx_24h,

        -- card's historical spending baseline (strictly before this row)
        COUNT(*)        OVER w_card_prior                AS card_n_prior,
        AVG(amt)        OVER w_card_prior                AS card_avg_amt_prior,
        STDDEV_SAMP(amt) OVER w_card_prior               AS card_std_amt_prior
    FROM tx
    WINDOW
        w_card       AS (PARTITION BY card_id ORDER BY ts, trans_num),
        w_card_prior AS (PARTITION BY card_id ORDER BY ts, trans_num
                         ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
),

-- ---------------------------------------------------------------------------
-- 2. Merchant & category profiles (past-only)
-- ---------------------------------------------------------------------------
merchant_profile AS (
    SELECT
        *,
        COUNT(*) OVER w_merch_prior                      AS merchant_tx_prior,
        AVG(amt) OVER w_merch_prior                      AS merchant_avg_amt_prior,

        -- label-delayed fraud history of the merchant
        COUNT(*)      OVER w_merch_labeled               AS merchant_n_labeled,
        SUM(is_fraud) OVER w_merch_labeled               AS merchant_fraud_labeled,

        AVG(amt) OVER (PARTITION BY category ORDER BY ts, trans_num
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS category_avg_amt_prior
    FROM card_velocity
    WINDOW
        w_merch_prior   AS (PARTITION BY merchant ORDER BY ts, trans_num
                            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
        w_merch_labeled AS (PARTITION BY merchant ORDER BY ts
                            RANGE BETWEEN UNBOUNDED PRECEDING
                                      AND INTERVAL {label_delay_days} DAY PRECEDING)
)

SELECT
    trans_num,
    card_id,
    merchant,
    category,
    ts,
    amt,
    gender,
    city_pop,
    date_diff('year', dob, CAST(ts AS DATE))                          AS age,
    hour(ts)                                                          AS hour,
    dayofweek(ts)                                                     AS dow,

    -- haversine distance between card-holder home and merchant (km)
    2 * 6371 * asin(sqrt(
        pow(sin(radians(merch_lat - lat) / 2), 2) +
        cos(radians(lat)) * cos(radians(merch_lat)) *
        pow(sin(radians(merch_lon - lon) / 2), 2)
    ))                                                                AS distance_km,

    -- velocity
    COALESCE(secs_since_last_tx, 7 * 86400)                           AS secs_since_last_tx,
    card_tx_1h,
    card_tx_24h,
    card_tx_7d,
    card_amt_24h,
    card_cat_tx_24h,
    card_n_prior,
    COALESCE(amt / NULLIF(card_avg_amt_prior, 0), 1.0)                AS amt_to_card_avg,
    COALESCE((amt - card_avg_amt_prior) / NULLIF(card_std_amt_prior, 0), 0.0)
                                                                      AS amt_zscore_card,

    -- merchant
    merchant_tx_prior,
    COALESCE(amt / NULLIF(merchant_avg_amt_prior, 0), 1.0)            AS amt_to_merchant_avg,
    COALESCE(amt / NULLIF(category_avg_amt_prior, 0), 1.0)            AS amt_to_category_avg,
    -- smoothed (Bayesian) merchant fraud rate: prior of 1 fraud in 200 tx
    (COALESCE(merchant_fraud_labeled, 0) + 1.0)
        / (COALESCE(merchant_n_labeled, 0) + 200.0)                   AS merchant_fraud_rate,

    is_fraud
FROM merchant_profile
ORDER BY ts, trans_num;

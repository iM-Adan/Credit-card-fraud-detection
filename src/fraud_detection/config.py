"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
SQL_DIR = ROOT / "sql"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

DEFAULT_DATA = DATA_RAW / "fraudTest.csv"

SEED = 42
TARGET = "is_fraud"

# Chronological hold-out: last 30% of the timeline is never seen during CV.
HOLDOUT_FRACTION = 0.30
# Merchant fraud labels are only used once they are this many days old.
LABEL_DELAY_DAYS = 7

CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos",
    "personal_care", "shopping_net", "shopping_pos", "travel",
]

NUMERIC_FEATURES = [
    # transaction / customer
    "amt_log", "hour", "is_night", "dow", "age", "city_pop_log", "distance_km", "gender_m",
    # card velocity (SQL window functions)
    "secs_since_last_tx_log", "card_tx_1h", "card_tx_24h", "card_tx_7d",
    "card_amt_24h_log", "card_cat_tx_24h",
    "amt_to_card_avg", "amt_zscore_card",
    # merchant / category (SQL window functions)
    "amt_to_merchant_avg", "amt_to_category_avg",
    "merchant_fraud_rate",
]
# Cumulative counts (card_n_prior, merchant_tx_prior) are computed but NOT used
# as model inputs: they only grow with calendar time, so they encode "how far
# into the dataset" a row is and drift between development and hold-out.

CATEGORY_FEATURES = [f"cat_{c}" for c in CATEGORIES]
FEATURES = NUMERIC_FEATURES + CATEGORY_FEATURES

# Ablation baseline: only what is on the raw transaction row (no SQL windows).
BASELINE_FEATURES = [
    "amt_log", "hour", "is_night", "dow", "age", "city_pop_log", "distance_km", "gender_m",
] + CATEGORY_FEATURES

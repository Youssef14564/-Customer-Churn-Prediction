from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "Churn"

REDUNDANT_CHARGE_COLUMNS: list[str] = [
    "Total day charge",
    "Total eve charge",
    "Total night charge",
    "Total intl charge",
]

TARIFF_RATES: dict[str, float] = {
    "day": 0.17,
    "eve": 0.085,
    "night": 0.045,
    "intl": 0.27,
}

RAW_NUMERICAL_FEATURES: list[str] = [
    "Account length",
    "Number vmail messages",
    "Total day minutes",
    "Total day calls",
    "Total eve minutes",
    "Total eve calls",
    "Total night minutes",
    "Total night calls",
    "Total intl minutes",
    "Total intl calls",
    "Customer service calls",
]

ENGINEERED_NUMERICAL_FEATURES: list[str] = [
    "Total minutes",
    "Total calls",
    "Day minutes ratio",
    "High service calls",
]

CORE_CATEGORICAL_FEATURES: list[str] = [
    "Area code",
    "International plan",
    "Voice mail plan",
]

OPTIONAL_STATE_FEATURE = "State"
VALID_AREA_CODES: list[str] = ["408", "415", "510"]

REQUIRED_INFERENCE_FEATURES: list[str] = RAW_NUMERICAL_FEATURES + CORE_CATEGORICAL_FEATURES

def encode_target(y: pd.Series | list[Any] | np.ndarray) -> pd.Series:
    series = pd.Series(y).copy()
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    mapping: dict[Any, int] = {
        True: 1,
        False: 0,
        1: 1,
        0: 0,
        "True": 1,
        "False": 0,
        "true": 1,
        "false": 0,
        "Yes": 1,
        "No": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
    }
    normalized = series.map(lambda v: v.strip() if isinstance(v, str) else v)
    mapped = normalized.map(mapping)
    if mapped.isna().any():
        invalid_vals = series[mapped.isna()].unique().tolist()
        raise ValueError(f"Unrecognized target values in '{TARGET_COLUMN}': {invalid_vals}")
    return mapped.astype(int)


def _normalize_area_code(series: pd.Series) -> pd.Series:
    def _fmt(val: Any) -> Any:
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, np.integer)):
            return str(int(val))
        if isinstance(val, (float, np.floating)):
            return str(int(round(val)))
        text = str(val).strip()
        if text.endswith(".0"):
            text = text[:-2]
        return text

    return series.map(_fmt).astype("object")


def _normalize_yes_no(series: pd.Series) -> pd.Series:
    def _fmt(val: Any) -> Any:
        if pd.isna(val):
            return np.nan
        if isinstance(val, (bool, np.bool_)):
            return "Yes" if bool(val) else "No"
        text = str(val).strip().lower()
        if text in {"yes", "y", "true", "1"}:
            return "Yes"
        if text in {"no", "n", "false", "0"}:
            return "No"
        return str(val).strip().title()

    return series.map(_fmt).astype("object")


def clean_input_dataframe(
    df: pd.DataFrame,
    require_state: bool = False,
) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, received {type(df).__name__}.")

    cleaned = df.copy()

    cols_to_drop = [
        col for col in ([TARGET_COLUMN] + REDUNDANT_CHARGE_COLUMNS) if col in cleaned.columns
    ]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    required_cols = list(REQUIRED_INFERENCE_FEATURES)
    if require_state:
        required_cols.append(OPTIONAL_STATE_FEATURE)

    missing_cols = [col for col in required_cols if col not in cleaned.columns]
    if missing_cols:
        raise ValueError(
            f"Input data is missing required columns: {missing_cols}. "
            f"Expected columns: {required_cols}"
        )

    if cleaned.empty:
        raise ValueError("Input data contains 0 customer rows.")

    for col in RAW_NUMERICAL_FEATURES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned["Area code"] = _normalize_area_code(cleaned["Area code"])
    cleaned["International plan"] = _normalize_yes_no(cleaned["International plan"])
    cleaned["Voice mail plan"] = _normalize_yes_no(cleaned["Voice mail plan"])

    if OPTIONAL_STATE_FEATURE in cleaned.columns:
        cleaned[OPTIONAL_STATE_FEATURE] = (
            cleaned[OPTIONAL_STATE_FEATURE]
            .map(lambda v: np.nan if pd.isna(v) else str(v).strip().upper())
            .astype("object")
        )

    return cleaned


def compute_estimated_charges(df: pd.DataFrame) -> pd.DataFrame:
    day_charge = pd.to_numeric(df["Total day minutes"], errors="coerce").fillna(0.0) * TARIFF_RATES["day"]
    eve_charge = pd.to_numeric(df["Total eve minutes"], errors="coerce").fillna(0.0) * TARIFF_RATES["eve"]
    night_charge = pd.to_numeric(df["Total night minutes"], errors="coerce").fillna(0.0) * TARIFF_RATES["night"]
    intl_charge = pd.to_numeric(df["Total intl minutes"], errors="coerce").fillna(0.0) * TARIFF_RATES["intl"]
    total_charge = day_charge + eve_charge + night_charge + intl_charge

    return pd.DataFrame(
        {
            "estimated_day_charge": day_charge.round(2),
            "estimated_eve_charge": eve_charge.round(2),
            "estimated_night_charge": night_charge.round(2),
            "estimated_intl_charge": intl_charge.round(2),
            "estimated_total_charge": total_charge.round(2),
        },
        index=df.index,
    )


class OrangeChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        include_state: bool = False,
        add_engineered_features: bool = True,
    ) -> None:
        self.include_state = include_state
        self.add_engineered_features = add_engineered_features

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OrangeChurnFeatureEngineer":
        _ = clean_input_dataframe(X, require_state=self.include_state)
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cleaned = clean_input_dataframe(X, require_state=self.include_state)

        if self.add_engineered_features:
            cleaned["Total minutes"] = (
                cleaned["Total day minutes"]
                + cleaned["Total eve minutes"]
                + cleaned["Total night minutes"]
                + cleaned["Total intl minutes"]
            )
            cleaned["Total calls"] = (
                cleaned["Total day calls"]
                + cleaned["Total eve calls"]
                + cleaned["Total night calls"]
                + cleaned["Total intl calls"]
            )
            cleaned["Day minutes ratio"] = cleaned["Total day minutes"] / (
                cleaned["Total minutes"].clip(lower=0.0) + 1e-6
            )
            cleaned["High service calls"] = (
                cleaned["Customer service calls"] >= 4
            ).astype(float)

        selected_cols = list(RAW_NUMERICAL_FEATURES)
        if self.add_engineered_features:
            selected_cols.extend(ENGINEERED_NUMERICAL_FEATURES)
        if self.include_state:
            selected_cols.append(OPTIONAL_STATE_FEATURE)
        selected_cols.extend(CORE_CATEGORICAL_FEATURES)

        return cleaned[selected_cols]


def build_feature_steps(
    include_state: bool = False,
    add_engineered_features: bool = True,
) -> list[tuple[str, Any]]:
    num_features = list(RAW_NUMERICAL_FEATURES)
    if add_engineered_features:
        num_features.extend(ENGINEERED_NUMERICAL_FEATURES)

    cat_features = (
        [OPTIONAL_STATE_FEATURE] if include_state else []
    ) + list(CORE_CATEGORICAL_FEATURES)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, cat_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return [
        (
            "feature_engineer",
            OrangeChurnFeatureEngineer(
                include_state=include_state,
                add_engineered_features=add_engineered_features,
            ),
        ),
        ("column_transformer", column_transformer),
    ]


def build_preprocessor(
    include_state: bool = False,
    add_engineered_features: bool = True,
) -> Pipeline:
    return Pipeline(
        steps=build_feature_steps(
            include_state=include_state,
            add_engineered_features=add_engineered_features,
        )
    )

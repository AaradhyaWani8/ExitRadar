import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import RANDOM_STATE

# DailyRate, HourlyRate, and MonthlyRate are excluded after the train-only audit
# showed near-zero correlation with MonthlyIncome (<= 0.045) and AttritionFlag.
BASE_NUMERIC_COLS = [
    "Age",
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

ENGINEERED_NUMERIC_COLS = [
    "IncomeVsRoleMedian",
    "PromotionGapRatio",
    "TenureRatio",
    "SatisfactionIndex",
    "RoleTenureRatio",
    "YearsPerCompany",
    "OverTimeDisengagement",
]

CATEGORICAL_COLS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

ALL_NUMERIC_COLS = BASE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add leakage-free HR attrition features fitted on training data only."""

    def fit(self, X: pd.DataFrame, y=None):
        df = self._as_dataframe(X)
        self.global_income_median_ = float(df["MonthlyIncome"].median())
        self.role_income_medians_ = (
            df.groupby("JobRole")["MonthlyIncome"].median().to_dict()
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._as_dataframe(X).copy()

        fallback = self.global_income_median_ if self.global_income_median_ > 0 else 1.0
        role_med = (
            df["JobRole"]
            .map(self.role_income_medians_)
            .fillna(fallback)
            .replace(0, fallback)
        )
        df["IncomeVsRoleMedian"] = df["MonthlyIncome"] / role_med
        df["PromotionGapRatio"] = df["YearsSinceLastPromotion"] / (
            df["YearsAtCompany"] + 1.0
        )
        df["TenureRatio"] = df["YearsAtCompany"] / (df["TotalWorkingYears"] + 1.0)
        df["SatisfactionIndex"] = df[
            [
                "JobSatisfaction",
                "EnvironmentSatisfaction",
                "RelationshipSatisfaction",
                "WorkLifeBalance",
            ]
        ].mean(axis=1)
        df["RoleTenureRatio"] = df["YearsInCurrentRole"] / (
            df["YearsAtCompany"] + 1.0
        )
        df["YearsPerCompany"] = df["TotalWorkingYears"] / (
            df["NumCompaniesWorked"] + 1.0
        )
        ot_binary = (df["OverTime"].astype(str) == "Yes").astype(float)
        df["OverTimeDisengagement"] = ot_binary * (4.0 - df["SatisfactionIndex"])

        return df[ALL_NUMERIC_COLS + CATEGORICAL_COLS]

    @staticmethod
    def _as_dataframe(X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureEngineer expects a pandas DataFrame input.")
        return X


def build_weighted_preprocessor() -> Pipeline:
    """Preprocessing pipeline for class-weighted models."""
    col_transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ALL_NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_COLS,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("features", FeatureEngineer()),
            ("preprocess", col_transformer),
        ]
    )


def get_weighted_feature_names(fitted_preprocessor: Pipeline) -> list[str]:
    return list(fitted_preprocessor.named_steps["preprocess"].get_feature_names_out())


def build_smotenc_prefix_steps(random_state: int = RANDOM_STATE) -> list[tuple]:
    """Pipeline prefix applying SMOTENC on scaled numeric + ordinal-encoded categoricals."""
    n_num = len(ALL_NUMERIC_COLS)
    n_cat = len(CATEGORICAL_COLS)
    num_indices = list(range(n_num))
    cat_indices = list(range(n_num, n_num + n_cat))

    encode_for_smote = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ALL_NUMERIC_COLS),
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                CATEGORICAL_COLS,
            ),
        ],
        remainder="drop",
    )

    ohe_after_smote = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_indices),
            (
                "cat",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                cat_indices,
            ),
        ],
        remainder="drop",
    )

    return [
        ("features", FeatureEngineer()),
        ("scale_and_ordinal", encode_for_smote),
        (
            "smotenc",
            SMOTENC(categorical_features=cat_indices, random_state=random_state),
        ),
        ("ohe_post_smote", ohe_after_smote),
    ]
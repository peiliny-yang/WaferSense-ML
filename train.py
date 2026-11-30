import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from features import extract_features


FEATURE_COLUMNS = [
    "defect_rate",
    "normalized_distance",
    "standard_deviation",
    "defect_linearity"
]


def build_feature_table(filtered_df):
    # Extract features from all selected wafers
    all_features = filtered_df["waferMap"].apply(extract_features)

    # Create the feature DataFrame
    features_df = pd.DataFrame(
        all_features.tolist(),
        index=all_features.index
    )

    # Add classification labels and production lots
    features_df["label"] = filtered_df["clean_label"]
    features_df["lotName"] = filtered_df["lotName"]

    return features_df


def split_dataset(features_df):
    # Prepare features, labels and production groups
    X = features_df[FEATURE_COLUMNS]
    y = features_df["label"]
    groups = features_df["lotName"]

    # Validate the data
    assert np.isfinite(X.to_numpy()).all()
    assert y.notna().all()
    assert groups.notna().all()

    # Create the data splitter
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    # Get training and testing indices
    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    # Create training and testing sets
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Check for overlapping production lots
    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    assert len(train_groups.intersection(test_groups)) == 0
    assert set(y_train) == set(y_test) == set(y)

    return X_train, X_test, y_train, y_test


def train_baseline(X_train, y_train):
    # Create and train the baseline model
    baseline_model = DummyClassifier(
        strategy="most_frequent"
    )

    baseline_model.fit(X_train, y_train)

    return baseline_model


def train_random_forest(X_train, y_train):
    # Create the random forest model
    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    # Train the model
    rf_model.fit(X_train, y_train)

    return rf_model
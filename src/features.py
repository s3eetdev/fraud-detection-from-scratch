from collections.abc import Iterable

import numpy as np
import pandas as pd


def validate_processed_features(
    data: pd.DataFrame, expected_columns: Iterable[str]
) -> None:
    """Validate the column names and order expected by the fitted model."""
    expected = pd.Index(expected_columns)
    if not data.columns.is_unique:
        raise ValueError("Processed data has duplicate columns")
    if data.columns.equals(expected):
        return

    missing = expected.difference(data.columns, sort=False).tolist()
    extra = data.columns.difference(expected, sort=False).tolist()
    if missing or extra:
        raise ValueError(
            f"Processed columns do not match the model schema. Missing: {missing}. "
            f"Unexpected: {extra}."
        )
    raise ValueError("Processed columns are in a different order than the model expects")


def build_features(data: pd.DataFrame, state=None):
    """Fit feature parameters on training data, or reuse them on new data.

    Returns (features, state). Call without state only on the training split.
    """
    fitting = state is None
    if fitting:
        state = {
            "columns": data.columns.tolist(),
            "categories": {},
            "minimums": {},
            "frequencies": {},
            "aggregates": {},
        }
    elif set(data.columns) != set(state["columns"]):
        raise ValueError("Input feature columns don't match training data")

    if not data.columns.is_unique or data.empty:
        raise ValueError("Expected nonempty data with unique columns")
    if "isFraud" in data.columns:
        raise ValueError("Pass features only, without the target")

    df = data.loc[:, state["columns"]].copy()

    def encode_category(col):
        if fitting:
            _, values = pd.factorize(df[col], sort=True)
            state["categories"][col] = {
                value: i for i, value in enumerate(values)
            }
        df[col] = (
            df[col].astype(object)
            .map(state["categories"][col])
            .fillna(-1)
            .astype("int32")
        )

    def encode_frequency(cols):
        for col in cols:
            if fitting:
                counts = df[col].value_counts(normalize=True, dropna=True).to_dict()
                counts[-1] = -1
                state["frequencies"][col] = counts
            df[col + "_FE"] = (
                df[col].map(state["frequencies"][col])
                .fillna(-1)
                .astype("float32")
            )

    def combine(col1, col2):
        name = f"{col1}_{col2}"
        df[name] = df[col1].astype(str) + "_" + df[col2].astype(str)
        encode_category(name)

    def aggregate(columns, keys, operations, ignore_missing=True):
        for col in columns:
            for key in keys:
                for op in operations:
                    name = (
                        f"{key}_{col}_ct" if op == "nunique"
                        else f"{col}_{key}_{op}"
                    )
                    if fitting:
                        values = df[col]
                        if ignore_missing:
                            values = values.mask(values == -1)
                        state["aggregates"][name] = (
                            values.groupby(df[key], sort=False).agg(op).to_dict()
                        )
                    df[name] = (
                        df[key].map(state["aggregates"][name])
                        .fillna(-1)
                        .astype("float32")
                    )

    # 1. Basic preprocessing
    for col in state["columns"]:
        if fitting:
            is_category = (
                isinstance(df[col].dtype, pd.CategoricalDtype)
                or pd.api.types.is_object_dtype(df[col])
                or pd.api.types.is_string_dtype(df[col])
            )
        else:
            is_category = col in state["categories"]

        if is_category:
            encode_category(col)
        elif col not in ["TransactionAmt", "TransactionDT"]:
            if fitting:
                minimum = df[col].min()
                state["minimums"][col] = (
                    0.0 if pd.isna(minimum) else float(minimum)
                )
            df[col] = (
                (df[col] - state["minimums"][col])
                .fillna(-1)
                .astype("float32")
            )

    # Consolidate blocks before adding new columns.
    df = df.copy()

    # 2. Preliminary features
    df["cents"] = (
        df["TransactionAmt"] - np.floor(df["TransactionAmt"])
    ).astype("float32")

    encode_frequency(["addr1", "card1", "card2", "card3", "P_emaildomain"])
    combine("card1", "addr1")
    combine("card1_addr1", "P_emaildomain")
    encode_frequency(["card1_addr1", "card1_addr1_P_emaildomain"])

    aggregate(
        ["TransactionAmt", "D9", "D11"],
        ["card1", "card1_addr1", "card1_addr1_P_emaildomain"],
        ["mean", "std"],
    )

    # 3. Magic UID and group aggregates
    df["day"] = df["TransactionDT"] / 86400
    df["uid"] = (
        df["card1_addr1"].astype(str) + "_"
        + np.floor(df["day"] - df["D1"]).astype(str)
    )
    encode_category("uid")
    encode_frequency(["uid"])

    aggregate(["TransactionAmt", "D4", "D9", "D10", "D15"], ["uid"], ["mean", "std"])
    aggregate([f"C{i}" for i in range(1, 15) if i != 3], ["uid"], ["mean"])
    aggregate([f"M{i}" for i in range(1, 10)], ["uid"], ["mean"])
    aggregate(["P_emaildomain", "dist1", "id_02", "cents"], ["uid"], ["nunique"], False)
    aggregate(["C14"], ["uid"], ["std"])
    aggregate(["C13", "V314"], ["uid"], ["nunique"], False)
    aggregate(["V127", "V136", "V309", "V307", "V320"], ["uid"], ["nunique"], False)

    df["outsider15"] = (np.abs(df["D1"] - df["D15"]) > 3).astype("int8")

    # 4. Month index, with the same reference date as the notebook
    dates = pd.to_datetime(
        df["TransactionDT"], unit="s", origin=pd.Timestamp("2017-11-30")
    )
    df["DT_M"] = ((dates.dt.year - 2017) * 12 + dates.dt.month).fillna(-1).astype("int32")
    aggregate(["DT_M"], ["uid"], ["nunique"], False)

    return df, state

import csv
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import validate_processed_features


TRANSACTION_CATEGORIES = [
    'ProductCD',
    *[f'card{i}' for i in range(1, 7)],
    'addr1', 'addr2',
    'P_emaildomain', 'R_emaildomain',
    *[f'M{i}' for i in range(1, 10)],
]

IDENTITY_CATEGORIES = [
    'DeviceType', 'DeviceInfo',
    *[f'id_{i}' for i in range(12, 39)]
]

TRANSACTION_COLUMNS = [
    'TransactionID', 'TransactionDT', 'TransactionAmt',
    'ProductCD', 'card1', 'card2', 'card3', 'card4', 'card5', 'card6',
    'addr1', 'addr2', 'dist1', 'dist2', 'P_emaildomain', 'R_emaildomain',
    'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10', 'C11',
    'C12', 'C13', 'C14', 'D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8',
    'D9', 'D10', 'D11', 'D12', 'D13', 'D14', 'D15', 'M1', 'M2', 'M3', 'M4',
    'M5', 'M6', 'M7', 'M8', 'M9',
]

v = [1, 3, 4, 6, 8, 11]
v += [13, 14, 17, 20, 23, 26, 27, 30]
v += [36, 37, 40, 41, 44, 47, 48]
v += [54, 56, 59, 62, 65, 67, 68, 70]
v += [76, 78, 80, 82, 86, 88, 89, 91]
v += [107, 108, 111, 115, 117, 120, 121, 123]
v += [124, 127, 129, 130, 136]
v += [138, 139, 142, 147, 156, 162]
v += [165, 160, 166]
v += [178, 176, 173, 182]
v += [187, 203, 205, 207, 215]
v += [169, 171, 175, 180, 185, 188, 198, 210, 209]
v += [218, 223, 224, 226, 228, 229, 235]
v += [240, 258, 257, 253, 252, 260, 261]
v += [264, 266, 267, 274, 277]
v += [220, 221, 234, 238, 250, 271]
v += [294, 284, 285, 286, 291, 297]
v += [303, 305, 307, 309, 310, 320]
v += [281, 283, 289, 296, 301, 314]

TRANSACTION_COLUMNS += [f'V{i}' for i in v]

IDENTITY_COLUMNS = [*[f'id_{i:02}' for i in range(1, 39)], 'DeviceType', 'DeviceInfo']

DTYPES = dict.fromkeys(TRANSACTION_COLUMNS + IDENTITY_COLUMNS, 'float32')
DTYPES.update(dict.fromkeys(TRANSACTION_CATEGORIES + IDENTITY_CATEGORIES, 'category'))
DTYPES.update({col.replace('_', '-'): DTYPES[col] for col in IDENTITY_COLUMNS})
DTYPES.update({'TransactionID': 'int64', 'isFraud': 'Int64'})
RAW_COLUMNS = [*TRANSACTION_COLUMNS, *IDENTITY_COLUMNS]
RAW_REQUIRED = ("TransactionID", "TransactionDT", "TransactionAmt")


def load_train_data(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the labeled IEEE-CIS training files as features and target."""
    transactions = _read_transactions(
        data_dir / 'train_transaction.csv', TRANSACTION_COLUMNS + ['isFraud']
    )
    y_train = transactions.pop('isFraud')
    if y_train.hasnans:
        raise ValueError('Training target isFraud has missing values')
    if not y_train.isin([0, 1]).all():
        raise ValueError('Training target isFraud must contain only 0 and 1')

    X_train = _merge_identity(transactions, data_dir / 'train_identity.csv')
    if not X_train.index.equals(y_train.index):
        raise ValueError('Training features and target have different TransactionID indices')

    return X_train, y_train.astype('int8')


def load_prediction_data(
    transaction_path: Path, identity_path: Path
) -> pd.DataFrame:
    """Load a pair of IEEE-CIS CSV files for prediction."""
    transactions = _read_transactions(transaction_path, TRANSACTION_COLUMNS)
    return _merge_identity(transactions, identity_path)


def load_input(
    input_path: Path,
    identity_path: Path | None = None,
    *,
    expected_columns: Iterable[str],
) -> tuple[pd.DataFrame, bool]:
    """Load input CSVs and return the data and whether it is processed."""
    header = _read_header(input_path)

    expected = pd.Index(expected_columns)
    raw_columns = set(TRANSACTION_COLUMNS) | set(IDENTITY_COLUMNS)
    derived_columns = set(expected) - raw_columns
    has_derived_columns = bool(derived_columns.intersection(header))
    if not has_derived_columns and identity_path is not None:
        return load_prediction_data(input_path, identity_path), False
    if not has_derived_columns and set(TRANSACTION_COLUMNS).issubset(header):
        raise ValueError("Raw input requires --identity with the identity CSV")

    columns = [column for column in header if column != "TransactionID"]
    validate_processed_features(pd.DataFrame(columns=columns), expected)
    if identity_path is not None:
        raise ValueError("Processed input uses a single CSV. Omit --identity")

    index_col = "TransactionID" if "TransactionID" in header else None
    data = pd.read_csv(input_path, index_col=index_col, dtype={"TransactionID": "int64"})
    if data.empty:
        raise ValueError(f"{input_path} has no transactions")
    if index_col:
        _validate_transaction_ids(data, input_path)
    return data, True


def raw_records_to_frame(records: list[dict]) -> pd.DataFrame:
    """Convert sparse raw API records to the same frame and dtypes as the CSV loader."""
    for record in records:
        unknown = set(record).difference(RAW_COLUMNS)
        if unknown:
            raise ValueError(f"Unknown raw fields: {sorted(unknown)}")
        if any(record.get(column) is None for column in RAW_REQUIRED):
            raise ValueError(f"Required raw fields: {', '.join(RAW_REQUIRED)}")
        for column, value in record.items():
            if value is not None and DTYPES[column] == "float32" and not isinstance(value, (int, float)):
                raise ValueError(f"{column} must be a number or null")

    raw = pd.DataFrame.from_records(records, columns=RAW_COLUMNS).astype({
        column: DTYPES[column] for column in RAW_COLUMNS
    })
    raw = raw.set_index("TransactionID")
    _validate_transaction_ids(raw, "request")
    _validate_raw_values(raw, "request")
    return raw


def _read_header(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        header = next(csv.reader(source), [])
    if not header:
        raise ValueError(f"{path} has no CSV header")
    if len(set(header)) != len(header):
        raise ValueError(f"{path} has duplicate columns")
    return header


def _read_transactions(path: Path, columns: list[str]) -> pd.DataFrame:
    _read_header(path)
    transactions = pd.read_csv(
        path, index_col='TransactionID', usecols=columns, dtype=DTYPES
    )
    if transactions.empty:
        raise ValueError(f'{path} has no transactions')
    _validate_transaction_ids(transactions, path)
    _validate_raw_values(transactions, path)
    return transactions


def _merge_identity(transactions: pd.DataFrame, path: Path) -> pd.DataFrame:
    _read_header(path)
    identity = pd.read_csv(path, index_col='TransactionID', dtype=DTYPES)
    identity = identity.rename(columns=lambda col: col.replace('-', '_'))
    if not identity.columns.is_unique:
        raise ValueError(f'{path} has duplicate columns after normalizing names')
    missing_columns = set(IDENTITY_COLUMNS) - set(identity.columns)
    if missing_columns:
        raise ValueError(f'{path} is missing identity columns: {sorted(missing_columns)}')
    _validate_transaction_ids(identity, path)

    identity = identity[IDENTITY_COLUMNS]
    _validate_raw_values(identity, path)
    return transactions.merge(
        identity,
        how='left',
        left_index=True,
        right_index=True,
        validate='one_to_one',
    )


def _validate_transaction_ids(data: pd.DataFrame, path: Path | str) -> None:
    if data.index.hasnans:
        raise ValueError(f'{path} has missing TransactionID')
    if not data.index.is_unique:
        raise ValueError(f'{path} has duplicate TransactionID')
    if (data.index < 0).any():
        raise ValueError(f'{path} has a negative TransactionID')


def _validate_raw_values(data: pd.DataFrame, source: Path | str) -> None:
    for column in ("TransactionDT", "TransactionAmt"):
        if column in data and (
            data[column].isna().any() or (data[column] < 0).any()
        ):
            raise ValueError(f"{source}: {column} must be present and nonnegative")
    for column in data.select_dtypes(include="floating"):
        if np.isinf(data[column]).any():
            raise ValueError(f"{source}: {column} contains infinite values")

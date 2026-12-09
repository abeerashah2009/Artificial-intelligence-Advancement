"""Safe CSV loading for customer data."""
import pandas as pd


def read_customers(path):
    """Read customer CSV while preserving legitimate category values."""
    return pd.read_csv(
        path,
        keep_default_na=False,
        na_values=[""],
        dtype={"customer_id": str},
    )

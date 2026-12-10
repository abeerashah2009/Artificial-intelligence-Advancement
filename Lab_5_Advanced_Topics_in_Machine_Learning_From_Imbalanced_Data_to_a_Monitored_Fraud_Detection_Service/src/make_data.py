"""Generate reproducible fraud data and log its profile to MLflow."""
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from fraudsim import generate
from common import DATA, REPORTS, SEED, TARGET, init_mlflow


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    df = generate(n=30000, seed=SEED)

    train, test = train_test_split(
        df,
        test_size=0.20,
        random_state=SEED,
        stratify=df[TARGET],
    )

    train.to_csv(DATA / "train.csv", index=False)
    test.to_csv(DATA / "test.csv", index=False)

    profile = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "fraud_rate": float(df[TARGET].mean()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "fraud_train_rate": float(train[TARGET].mean()),
        "fraud_test_rate": float(test[TARGET].mean()),
        "missing_values": {
            key: int(value)
            for key, value in df.isna().sum().items()
            if value > 0
        },
        "seed": SEED,
    }

    profile_path = REPORTS / "data_profile.json"
    profile_path.write_text(json.dumps(profile, indent=2))

    mlflow = init_mlflow()
    with mlflow.start_run(run_name="reproducible-data-generation") as run:
        mlflow.set_tags({"task": "data", "seed": str(SEED)})
        mlflow.log_params({
            "rows": len(df),
            "seed": SEED,
            "test_size": 0.20,
            "target_rate": 0.03,
        })
        mlflow.log_metrics({
            "fraud_rate": profile["fraud_rate"],
            "train_rows": profile["train_rows"],
            "test_rows": profile["test_rows"],
        })
        mlflow.log_artifact(str(profile_path))

    print(json.dumps(profile, indent=2))
    print(f"\nMLflow run ID: {run.info.run_id}")


if __name__ == "__main__":
    main()

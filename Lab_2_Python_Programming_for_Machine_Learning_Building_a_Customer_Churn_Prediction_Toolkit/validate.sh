#!/usr/bin/env bash

cd "$(dirname "$0")"

PASS=0
FAIL=0

check() {
    LABEL="$1"
    shift
    if "$@"; then
        echo "[PASS] $LABEL"
        PASS=$((PASS + 1))
    else
        echo "[FAIL] $LABEL"
        FAIL=$((FAIL + 1))
    fi
}

echo "===== CUSTOMER CHURN TOOLKIT VALIDATION ====="

check "Python virtual environment" test -x .venv/bin/python
check "Pinned requirements lock" test -s requirements.lock
check "Raw customer dataset" test -s data/raw/customers.csv
check "Processed customer dataset" test -s data/processed/customers_clean.csv
check "NumPy module" test -s mlkit/numops.py
check "Data cleaning module" test -s mlkit/clean.py
check "Feature pipeline module" test -s mlkit/features.py
check "Training module" test -s mlkit/train.py
check "Prediction CLI module" test -s mlkit/predict.py
check "FastAPI module" test -s mlkit/api.py
check "NumPy GD module" test -s mlkit/gd_logreg.py
check "Saved churn model" test -s models/churn_model.joblib
check "Model metadata" test -s models/model_metadata.json
check "Training metrics report" test -s reports/metrics.json
check "Batch predictions CSV" test -s reports/predictions.csv
check "GD loss chart" test -s reports/figures/gd_loss.png

echo
echo "===== DATASET CHECKS ====="
.venv/bin/python - <<'PY'
import pandas as pd
raw = pd.read_csv("data/raw/customers.csv")
clean = pd.read_csv("data/processed/customers_clean.csv")
assert len(raw) == 5050, len(raw)
assert len(clean) == 5000, len(clean)
assert clean["contract"].nunique() == 3
assert set(clean["churn"].dropna().unique()) == {0, 1}
assert clean["internet_service"].isna().sum() > 0
assert clean["monthly_charges"].max() <= 200
print("[PASS] Raw and cleaned dataset checks")
PY
if [ $? -eq 0 ]; then PASS=$((PASS + 1)); else FAIL=$((FAIL + 1)); fi

echo
echo "===== CHART CHECKS ====="
.venv/bin/python - <<'PY'
from pathlib import Path
from PIL import Image
names = [
    "tenure_by_churn.png",
    "churn_by_contract.png",
    "correlation_heatmap.png",
    "monthly_by_churn.png",
]
for name in names:
    path = Path("reports/figures") / name
    assert path.is_file(), f"Missing {path}"
    with Image.open(path) as img:
        assert img.size == (1000, 600), (name, img.size)
print("[PASS] Four EDA charts exist and are 1000x600")
PY
if [ $? -eq 0 ]; then PASS=$((PASS + 1)); else FAIL=$((FAIL + 1)); fi

echo
echo "===== MODEL METADATA CHECK ====="
.venv/bin/python - <<'PY'
import json
from pathlib import Path
meta = json.loads(Path("models/model_metadata.json").read_text())
assert meta["sklearn"] == "1.5.1"
assert 0 < meta["threshold"] < 1
assert meta["test_metrics_tuned_threshold"]["recall"] >= 0.65
print("[PASS] Model metadata and tuned recall")
PY
if [ $? -eq 0 ]; then PASS=$((PASS + 1)); else FAIL=$((FAIL + 1)); fi

echo
echo "===== BATCH OUTPUT CHECK ====="
.venv/bin/python - <<'PY'
import pandas as pd
df = pd.read_csv("reports/predictions.csv")
assert len(df) == 5, len(df)
assert list(df.columns) == ["customer_id", "churn_probability", "churn_pred"]
assert df["churn_pred"].isin([0, 1]).all()
print("[PASS] Five batch predictions have valid columns and labels")
PY
if [ $? -eq 0 ]; then PASS=$((PASS + 1)); else FAIL=$((FAIL + 1)); fi

echo
echo "===== PYTEST SUITE ====="
.venv/bin/python -m pytest -q
if [ $? -eq 0 ]; then
    PASS=$((PASS + 1))
    echo "[PASS] Complete pytest suite"
else
    FAIL=$((FAIL + 1))
    echo "[FAIL] Complete pytest suite"
fi

echo
echo "===== API CHECKS ====="
HEALTH=$(curl -s http://127.0.0.1:8000/health)
echo "$HEALTH" | jq .
if echo "$HEALTH" | jq -e '.status == "ok"' >/dev/null; then
    PASS=$((PASS + 1))
    echo "[PASS] API health endpoint"
else
    FAIL=$((FAIL + 1))
    echo "[FAIL] API health endpoint"
fi

COUNT=$(curl -s -X POST http://127.0.0.1:8000/predict \
    -H 'Content-Type: application/json' \
    -d @data/api_request.json | jq '.predictions | length')
if [ "$COUNT" = "2" ]; then
    PASS=$((PASS + 1))
    echo "[PASS] API returns two predictions"
else
    FAIL=$((FAIL + 1))
    echo "[FAIL] API prediction count: $COUNT"
fi

STATUS=$(curl -s -o /dev/null -w "%{http_code}" \
    -X POST http://127.0.0.1:8000/predict \
    -H 'Content-Type: application/json' \
    -d '[{"customer_id":"BAD","tenure_months":10,"monthly_charges":50,"total_charges":500,"contract":"Month-to-month","internet_service":"DSL","payment_method":"Credit card","support_calls":0,"senior_citizen":3}]')
if [ "$STATUS" = "422" ]; then
    PASS=$((PASS + 1))
    echo "[PASS] API rejects invalid schema with HTTP 422"
else
    FAIL=$((FAIL + 1))
    echo "[FAIL] Invalid schema HTTP status: $STATUS"
fi

ROUTES=$(curl -s http://127.0.0.1:8000/openapi.json | jq -r '.paths | keys | join(",")')
if [ "$ROUTES" = "/health,/predict" ]; then
    PASS=$((PASS + 1))
    echo "[PASS] OpenAPI documents health and predict routes"
else
    FAIL=$((FAIL + 1))
    echo "[FAIL] OpenAPI routes: $ROUTES"
fi

echo
echo "===== FINAL RESULT ====="
echo "PASSED: $PASS"
echo "FAILED: $FAIL"

if [ "$FAIL" -eq 0 ]; then
    echo "ALL VALIDATION CHECKS PASSED"
    exit 0
else
    echo "VALIDATION NEEDS ATTENTION"
    exit 1
fi

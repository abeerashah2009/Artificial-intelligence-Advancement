#!/usr/bin/env bash

cd "$(dirname "$0")"

TOTAL=0
PASSED=0

check() {
    TOTAL=$((TOTAL + 1))
    printf '\n[%02d] %s ... ' "$TOTAL" "$1"

    if "${@:2}"; then
        echo "PASS"
        PASSED=$((PASSED + 1))
    else
        echo "FAIL"
    fi
}

api_tests() {
    local low batch invalid

    low=$(curl -fsS -X POST http://localhost:8000/predict \
        -H "Content-Type: application/json" \
        --data-binary @service/sample_low.json) || return 1

    echo "$low" | python -c \
        "import json,sys; d=json.load(sys.stdin); assert d['decision']=='approve'"

    batch=$(curl -fsS -X POST http://localhost:8000/predict/batch \
        -H "Content-Type: application/json" \
        --data-binary @service/sample_batch.json) || return 1

    echo "$batch" | python -c \
        "import json,sys; d=json.load(sys.stdin); assert len(d['results'])==2"

    invalid=$(curl -s -o /dev/null -w '%{http_code}' \
        -X POST http://localhost:8000/predict \
        -H "Content-Type: application/json" \
        --data-binary @service/sample_invalid.json)

    test "$invalid" = "422"
}

echo "========== FINAL LAB VALIDATION =========="

check "Task 1 source and result files" \
    test -s src/search_agent.py -a -s reports/search_results.json

check "Task 1 search report is valid JSON" \
    python -c "import json; json.load(open('reports/search_results.json'))"

check "Task 2 clean dataset: 5000 rows, no duplicates" \
    python -c "import pandas as p; d=p.read_csv('data/loans_clean.csv'); assert len(d)==5000 and not d.duplicated().any()"

check "Task 3 baseline model and metrics" \
    test -s models/baseline_logreg.joblib -a -s reports/baseline_metrics.json

check "Task 4 tuned model and reports" \
    test -s models/loan_model.joblib -a -s reports/tuning.json -a -s reports/overfit.json

check "Task 5 ticket classifier and metrics" \
    test -s models/ticket_clf.joblib -a -s reports/ticket_metrics.json

check "Task 6 segmented dataset has 1200 rows" \
    python -c "import pandas as p; d=p.read_csv('data/customers_segmented.csv'); assert len(d)==1200"

check "Task 6 segmentation report is valid JSON" \
    python -c "import json; json.load(open('reports/segments.json'))"

check "Task 7 fairness artifacts and model card" \
    test -s models/loan_model_fair.joblib -a -s reports/fairness.json -a -s reports/model_card.md

check "Task 8 service files and copied model" \
    test -s service/app.py -a -s service/features.py -a -s service/Dockerfile -a -s service/models/loan_model_fair.joblib

check "API health endpoint returns OK" \
    bash -c "curl -fsS http://localhost:8000/health | python -c \"import json,sys; assert json.load(sys.stdin)['status']=='ok'\""

check "Docker is healthy and runs as non-root" \
    bash -c "test \"\$(sudo docker inspect --format '{{.State.Health.Status}}' loan-api)\" = healthy && test \"\$(sudo docker exec loan-api id -u)\" = 10001"

check "Prediction, batch and invalid-input API tests" api_tests

echo
echo "========== VALIDATION SUMMARY =========="
echo "Passed: $PASSED / $TOTAL"

if [ "$PASSED" -eq "$TOTAL" ]; then
    echo "ALL CHECKS PASSED"
    exit 0
else
    echo "SOME CHECKS FAILED"
    exit 1
fi

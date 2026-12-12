# Support Ticket Triage Pipeline

A terminal-based NLP project that processes customer support tickets, classifies their categories, extracts important entities, detects sentiment, assigns priority, and exposes predictions through a Dockerized FastAPI service.

## Project Overview

The pipeline covers seven tasks:

1. Text preprocessing, tokenization, stemming and lemmatization.
2. Synthetic support-ticket generation and exploratory data analysis.
3. Bag-of-Words, TF-IDF similarity and near-duplicate detection.
4. Ticket classification using TF-IDF and Logistic Regression.
5. Named Entity Recognition using spaCy and custom EntityRuler patterns.
6. Sentiment analysis and semantic search using MiniLM embeddings.
7. FastAPI deployment with Docker, input validation and performance testing.

## Dataset

- Generated tickets: 2,000
- Exact duplicate texts removed: 105
- Unique tickets after deduplication: 1,895
- Categories: account, billing, shipping and technical
- Train/test split: 1,516 / 379

## Key Results

### Task 1 — Text Preprocessing
- NLTK and spaCy tokenization.
- Porter stemming and WordNet lemmatization.
- spaCy lemmatization in context.
- Special tokens preserve order IDs, error codes, email addresses and monetary values.

### Task 2 — Exploratory Data Analysis
- Dataset contains 2,000 generated tickets.
- Vocabulary size: 313.
- Hapax legomena: 122.
- Exact duplicate texts: 105.
- Conflicting labels among distinct duplicate texts: 6.

### Task 3 — Text Similarity
- Deduplicated documents: 1,895.
- Bag-of-Words matrix: 1,895 × 304.
- TF-IDF matrix: 1,895 × 831.
- Near-duplicate pairs at cosine similarity >= 0.90: 2,180.

### Task 4 — Ticket Classification
- Model: TF-IDF + Logistic Regression.
- Best parameters: C = 0.5, class_weight = None, unigram features.
- Cross-validation macro-F1: 0.970.
- Test accuracy: 0.979.
- Test macro-F1: 0.975.
- Test samples: 379.

### Task 5 — Named Entity Recognition
Hybrid spaCy pipeline combining EntityRuler and statistical NER.

Custom entity types:
- ORDER_ID
- ERROR_CODE
- EMAIL
- DEVICE

Evaluation results:
- Custom entity types achieved precision, recall and F1 of 1.000 on the evaluation dataset.
- MONEY was also evaluated using spaCy's statistical NER.

### Task 6 — Sentiment and Semantic Search
- Sentiment analysis using a pretrained SST-2 model.
- MiniLM sentence embeddings: 1,895 × 384.
- Mean semantic retrieval hit@5: 1.00.
- TF-IDF retrieval hit@5: 0.40.
- TF-IDF and MiniLM classification macro-F1: 0.975 each.

### Task 7 — FastAPI and Docker Deployment
- FastAPI endpoints for health checks, single-ticket analysis and batch analysis.
- Docker image: ticket-nlp-api:1.0.
- Container port: 8080 (host) mapped to 8000 (container).
- Health endpoint verified successfully.
- Invalid short text and empty batch requests returned HTTP 422.
- Average latency across 10 requests: approximately 0.106 seconds.
- Container memory usage during measurement: approximately 587 MiB.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API and model health |
| POST | `/analyze` | Analyze one ticket |
| POST | `/analyze/batch` | Analyze multiple tickets |

Example single-ticket request:

```bash
curl -X POST http://localhost:8080/analyze \
  -H "Content-Type: application/json" \
  -d '{"text":"URGENT: My order ORD-882341 is delayed. I paid $79.99 and have not received it."}'
```

Example batch request:

```bash
curl -X POST http://localhost:8080/analyze/batch \
  -H "Content-Type: application/json" \
  -d '{"texts":["My order has not arrived","The app shows error E-503"]}'
```

## Running the API

Build the Docker image:

```bash
sudo docker build -t ticket-nlp-api:1.0 .
```

Run the container:

```bash
sudo docker run -d \
  --name ticket-api \
  -p 8080:8000 \
  --memory 3g \
  ticket-nlp-api:1.0
```

Check health:

```bash
curl http://localhost:8080/health
```

Stop the container:

```bash
sudo docker stop ticket-api
```

## Project Structure

```text
Lab_10_Natural_Language_Processing_Building_a_Support_Ticket_Triage_Pipeline/
├── evidence/
├── app.py
├── nlp_utils.py
├── test_nlp_utils.py
├── generate_tickets.py
├── eda.py
├── similarity.py
├── near_dupes.py
├── train_classifier.py
├── analyse_classifier.py
├── ner_extract.py
├── sentiment.py
├── semantic_search.py
├── requirements-api.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── answers.txt
└── README.md
```

## Evidence

The `evidence/` directory contains command outputs, evaluation results, verification checks and deployment measurements for Tasks 1–7.

## Notes

- The dataset and trained model files are generated locally.
- Large model binaries, datasets, virtual environments and runtime files are excluded from Git using `.gitignore`.
- The Docker image includes the model assets required to run the API.
- The sentiment model is pretrained on SST-2; its predictions should be interpreted carefully for support-ticket language.
- Results are based on a synthetic support-ticket dataset and may differ on real-world customer data.

## Technologies

Python, NLTK, spaCy, scikit-learn, Transformers, Sentence Transformers, FastAPI, Docker and Linux.

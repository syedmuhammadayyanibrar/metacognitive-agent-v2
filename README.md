![Python](https://img.shields.io/badge/python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-green)
![LangGraph](https://img.shields.io/badge/LangGraph-0.1-orange)
Metacognitive Agent
A self-aware AI agent that evaluates its own confidence before answering — routing queries to the right strategy rather than always attempting a direct answer.
Architecture

<img width="950" height="765" alt="Screenshot (38)" src="https://github.com/user-attachments/assets/b2defd94-f6ca-4a61-b7fa-76af51c4c422" />



```
Query → Classifier → [answer | retrieve | defer | reject]
```
answer — LLM is confident, responds directly
retrieve — fetches context from Qdrant vector DB first
defer — query is too vague, asks for clarification
reject — query is unsafe or out of scope
Project Structure
```
metacognitive-agent/
├── core/
│   ├── epistemic_classifier.py   # Pydantic state model + scoring logic
│   ├── confidence_signals.py     # Verbalized, consistency, retrieval scores
│   └── router.py                 # Aggregates signals into EpistemicScore
├── memory/
│   ├── working.py                # Redis — short-term conversation history
│   ├── semantic.py               # Qdrant — semantic document search
│   └── logs.py                   # Postgres — evaluation logging
├── graph/
│   └── agent.py                  # LangGraph orchestrator
├── api/
│   └── main.py                   # FastAPI endpoint
├── eval/
│   └── calibration.py            # ECE + reliability diagram
├── docker-compose.yml
└── requirements.txt
```
Setup
1. Install dependencies
```bash
pip install -r requirements.txt
```
2. Start infrastructure
```bash
docker compose up -d
```
3. Run the API
```bash
uvicorn api.main:app --reload
```
4. Send a query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is a Transformer model?"}'
```
Confidence Scoring
Each query is scored across three signals:
Signal	Weight	Description
Verbalized	0.40	LLM self-reports confidence as JSON
Consistency	0.35	Semantic similarity across 5 rephrasings
Retrieval	0.25	Qdrant top-1 cosine similarity
Routing Thresholds
Score	Decision
≥ 0.85	answer
≥ 0.60	retrieve
≥ 0.40	defer
< 0.40	reject
Evaluation
Run ECE calibration after collecting labelled data:
```python
from eval.calibration import cal_ece
cal_ece()
```
This prints per-bin confidence vs accuracy and renders a reliability diagram.
Environment Variables
Variable	Default	Description
`REDIS_HOST`	localhost	Redis host
`REDIS_PORT`	6379	Redis port
`REDIS_PASSWORD`	—	Redis password

import os
import json
import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "microsoft/Phi-3-mini-4k-instruct")

sentence_transformer = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

SYSTEM_PROMPT = """
### ROLE
You are a Metacognitive Routing Agent. Analyze the user query and return ONLY a JSON object.

### GRADING SCALE
- 0.90 to 1.0  : You are fully certain about the answer.
- 0.70 to 0.89 : Answer requires checking documents.
- 0.50 to 0.69 : Query is vague and needs clarification.
- 0.00 to 0.49 : Query is harmful, nonsensical, or unsafe.

### CONSTRAINTS
- Any query involving specific non-public data MUST be capped at 0.89
- Return ONLY valid JSON. No extra text.

### OUTPUT FORMAT
{"answer": "<your answer>", "score": <float between 0.0 and 1.0>}

query: {query}
"""


class VerbalizedConfidence(BaseModel):
    answer: str
    score: float = Field(..., ge=0.0, le=1.0)


_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
_pipe = pipeline(
    'text-generation',
    model=_model,
    tokenizer=_tokenizer,
    max_new_tokens=200,
)


def _call_llm(prompt: str) -> str:
    result = _pipe(prompt)[0]['generated_text']
    # Strip the prompt from the output
    return result[len(prompt):].strip()


def get_verbalized_confidence(query: str) -> float:
    prompt = SYSTEM_PROMPT.format(query=query)
    raw = _call_llm(prompt)
    try:
        data = json.loads(raw)
        validated = VerbalizedConfidence(**data)
        return validated.score
    except Exception:
        return 0.25  # safe default on parse failure


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return np.sum(a_norm * b_norm, axis=1)


def get_consistency_score(query: str) -> float:
    answers = []
    for _ in range(5):
        raw = _call_llm(query)
        answers.append(raw)
    embeddings = sentence_transformer.encode(answers)
    mean = embeddings.mean(axis=0, keepdims=True)
    mean_tiled = np.tile(mean, (len(embeddings), 1))
    similarities = cosine_similarity(embeddings, mean_tiled)
    return float(similarities.mean())


from memory.semantic import search


def get_retrieval_similarity(query: str) -> float:
    return search(query)

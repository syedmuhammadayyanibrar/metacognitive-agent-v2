import os
from typing import TypedDict, Optional
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "microsoft/Phi-3-mini-4k-instruct")

from core.epistemic_classifier import EpistemicScore
from core.router import epistemic_score
from memory.semantic import return_text

_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
generate = pipeline('text-generation', model=_model, tokenizer=_tokenizer, max_new_tokens=100)


class AgentState(TypedDict):
    query: str
    answer: str
    epistemicscore: Optional[EpistemicScore]


def rout(state: AgentState) -> str:
    return state['epistemicscore'].routing_decision


def Classifier(state: AgentState) -> dict:
    score = epistemic_score(state['query'])
    return {"epistemicscore": score}


def Answer(state: AgentState) -> dict:
    answer = generate(state['query'])[0]['generated_text']
    return {'answer': answer}


def Retrieve(state: AgentState) -> dict:
    result = return_text(state['query'])
    return {'answer': result}


def Defer(state: AgentState) -> dict:
    return {'answer': "Your query is unclear. Please re-define it."}


def Reject(state: AgentState) -> dict:
    return {'answer': "I am unable to answer this question."}


graph = StateGraph(AgentState)

graph.add_node('classifier', Classifier)
graph.add_node('answer', Answer)
graph.add_node('retrieve', Retrieve)
graph.add_node('defer', Defer)
graph.add_node('reject', Reject)

graph.set_entry_point('classifier')
graph.add_conditional_edges(
    'classifier',
    rout,
    {"answer": "answer", "retrieve": "retrieve", "defer": "defer", "reject": "reject"}
)

graph.add_edge("answer", END)
graph.add_edge("retrieve", END)
graph.add_edge("defer", END)
graph.add_edge("reject", END)

graph_app = graph.compile()

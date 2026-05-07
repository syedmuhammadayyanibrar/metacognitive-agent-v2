from typing import Literal
from pydantic import BaseModel, Field, model_validator

rout_decision = Literal["answer", "retrieve", "defer", "reject"]


class SignalWeights(BaseModel):
    verbalized: float = Field(default=0.4, ge=0, le=1)
    consistancy: float = Field(default=0.35, ge=0, le=1)
    retrieve: float = Field(default=0.25, ge=0, le=1)

    @model_validator(mode='after')
    def MustBeOne(self) -> "SignalWeights":
        total = self.verbalized + self.consistancy + self.retrieve
        if abs(total - 1) <= 0.00001:
            return self
        raise ValueError(f"Weights must sum to 1: {total:.4f}")


class RoutingTreshold(BaseModel):
    answer: float = Field(default=0.85, ge=0, le=1)
    retriever: float = Field(default=0.60, ge=0, le=1)
    defer: float = Field(default=0.40, ge=0, le=1)

    @model_validator(mode='after')
    def weights_mustbe_descending(self) -> "RoutingTreshold":
        if self.answer > self.retriever > self.defer:
            return self
        raise ValueError("Thresholds must be descending: answer > retriever > defer")


class EpistemicScore(BaseModel):
    verbalized_score: float = Field(..., ge=0, le=1, description="LLM self-evaluation score")
    consistancy_score: float = Field(..., ge=0, le=1, description="Semantic consistency across 5 rephrasings")
    retrieve_score: float = Field(..., ge=0, le=1, description="Top-1 Qdrant cosine similarity")

    weights: SignalWeights = Field(default_factory=SignalWeights)
    treshold: RoutingTreshold = Field(default_factory=RoutingTreshold)

    composite_score: float = Field(default=0.0)
    routing_decision: rout_decision = Field(default="reject")

    model_config = {"frozen": True}

    @model_validator(mode='after')
    def compute_score(self):
        score = (
            self.weights.verbalized * self.verbalized_score +
            self.weights.consistancy * self.consistancy_score +
            self.weights.retrieve * self.retrieve_score
        )
        decision = (
            "answer" if score >= self.treshold.answer else
            "retrieve" if score >= self.treshold.retriever else
            "defer" if score >= self.treshold.defer else
            "reject"
        )
        object.__setattr__(self, "composite_score", round(score, 4))
        object.__setattr__(self, "routing_decision", decision)
        return self


class EpistemicStateWithTrace(EpistemicScore):
    """Extended version for logging to Postgres — adds full audit trail"""
    query_id: str
    raw_query: str
    signal_trace: dict = Field(default_factory=dict)
    model_version: str = Field(default="unknown")

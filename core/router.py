from core.epistemic_classifier import EpistemicScore
from core.confidence_signals import get_verbalized_confidence, get_consistency_score, get_retrieval_similarity


def epistemic_score(query: str) -> EpistemicScore:
    result = EpistemicScore(
        verbalized_score=get_verbalized_confidence(query),
        consistancy_score=get_consistency_score(query),
        retrieve_score=get_retrieval_similarity(query),
    )
    return result

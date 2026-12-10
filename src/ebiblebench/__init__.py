"""Reusable machinery for manufacturing rigorous eBible benchmarks."""

from .corpus import CorpusPair
from .experiment import ExperimentContext, load_experiment, validate_trials
from .hybrid_tls import install as _install_hybrid_tls
from .models import Completion, Message, TrialResult, TrialSpec
from .retrieval import BM25Retriever, BranchingBM25, RandomRetriever, SearchResult

__all__ = [
    "BM25Retriever",
    "BranchingBM25",
    "Completion",
    "CorpusPair",
    "ExperimentContext",
    "Message",
    "RandomRetriever",
    "SearchResult",
    "TrialResult",
    "TrialSpec",
    "load_experiment",
    "validate_trials",
]

__version__ = "0.1.0"

_install_hybrid_tls()

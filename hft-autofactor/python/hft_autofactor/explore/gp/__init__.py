"""Strongly typed genetic programming for causal time-series factors."""
from .engine import GPConfig, GPResult, SearchBrief, run_gp_search

__all__ = ["GPConfig", "GPResult", "SearchBrief", "run_gp_search"]

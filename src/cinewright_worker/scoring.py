"""Scorers for the quality loop (#16): rate a job's candidates against its prompt, so the worker keeps the best one.

A scorer runs inside the worker process, like the engine adapter, and is standard library only on this side; a real
scorer (a local vision-language model) drives its own serving engine. The worker hands it every candidate of a job at
once, after the engine generated them all, so a scorer that loads a model loads it once per job.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class Candidate:
    """One generated candidate: its index in the job and its output files as (path, media type)."""

    index: int
    seed: int
    files: tuple[tuple[str, str], ...]


class ScorerError(Exception):
    """The scorer could not rate the candidates; the job fails with `code`."""

    def __init__(self, message: str, code: str = "scoring_failed") -> None:
        super().__init__(message)
        self.code = code


@runtime_checkable
class Scorer(Protocol):
    """Rates candidates against a prompt; higher is better."""

    name: str  # reported at registration (`WorkerRegistration.scorer`) and in the job's log events

    def score(self, prompt: str, candidates: Sequence[Candidate]) -> list[float]:
        """One score per candidate, in their order, each from 0 (does not match the prompt) to 1 (matches it fully)."""


def best(scores: Sequence[float]) -> int:
    """The index of the highest score; the earliest candidate wins a tie, so the same scores keep the same candidate."""
    if not scores:
        raise ValueError("no scores to choose from")
    return max(range(len(scores)), key=lambda index: (scores[index], -index))


class MockScorer:
    """Stands in for a vision-language model with the mock engine: a candidate's score comes from its files' bytes.

    Deterministic (the same bytes score the same) and needs no GPU; it does not look at the prompt.
    """

    name = "mock-scorer"

    def score(self, prompt: str, candidates: Sequence[Candidate]) -> list[float]:
        scores = []
        for candidate in candidates:
            digest = hashlib.sha256()
            for path, _media_type in candidate.files:
                with open(path, "rb") as file:
                    digest.update(file.read())
            scores.append(int.from_bytes(digest.digest()[:4], "big") / 2**32)
        return scores

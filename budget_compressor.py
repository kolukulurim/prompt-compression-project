"""Budgeted paragraph selection. No model loading, training, or dependencies."""
from dataclasses import dataclass
from math import isfinite
from operator import index
from typing import Callable, Sequence


@dataclass(frozen=True)
class Selection:
    kept: tuple
    prompt: str
    prompt_tokens: int
    budget: int


def select_under_budget(question: str, chunks: Sequence[str], scores: Sequence[float],
                        budget: int, build_prompt: Callable, count_tokens: Callable) -> Selection:
    """Greedy descending-score packing, stable ties, original-order rendering.

    Scores may be signed logits: no thresholding or gold labels are used.
    Count the exact generation prompt, not individually tokenized paragraphs.
    An impossible instruction/question overhead is an error, not silent overflow.
    Output tokens must be reserved separately from this input-only budget.
    """
    if isinstance(budget, bool):
        raise ValueError('budget must be a nonnegative integer')
    try:
        budget = index(budget)
    except TypeError as exc:
        raise ValueError('budget must be a nonnegative integer') from exc
    if budget < 0:
        raise ValueError('budget must be a nonnegative integer')
    if len(chunks) != len(scores):
        raise ValueError('Exactly one score is required per paragraph')
    scores = [float(s) for s in scores]
    if not all(isfinite(s) for s in scores):
        raise ValueError('Scores must be finite')

    def render(positions):
        prompt = build_prompt(question, [chunks[i] for i in sorted(positions)])
        n = count_tokens(prompt)
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError('count_tokens must return a nonnegative Python integer')
        return prompt, n

    kept = []
    prompt, n = render(kept)
    if n > budget:
        raise ValueError(f'Question/instruction overhead ({n}) exceeds budget ({budget})')
    for i in sorted(range(len(chunks)), key=lambda i: (-scores[i], i)):
        trial = sorted(kept + [i])
        trial_prompt, trial_tokens = render(trial)
        if trial_tokens <= budget:
            kept, prompt, n = trial, trial_prompt, trial_tokens
    return Selection(tuple(kept), prompt, n, budget)

"""Pick paragraphs to fit a token budget, instead of keeping a fixed number k (ready, but not used in our runs yet).

Group members: Madhumita Kolukuluri, Swapnanil Bala and Anupama Kolsur (CS6120, prompt compression on HotpotQA)

The notebook always keeps a fixed number of paragraphs (k = 1-5). This module keeps adding the best-scored
paragraphs for as long as the whole prompt still fits in a token budget, so a few long paragraphs can't blow up
the prompt, and short ones leave room for more. It loads no model and needs no libraries: you pass in the
scores, a prompt builder and a token counter. Tests: test_budget_compressor.py.

Output: nothing on disk; select_under_budget() returns which paragraphs to keep.
Where it fits: an optional step between scoring the paragraphs and building the prompt, instead of the
notebook's fixed top-k. Not used in our runs yet (see "What's next" in the README).
"""
from dataclasses import dataclass
from math import isfinite
from operator import index
from typing import Callable, Sequence


# The result: kept paragraph positions (in original order), the final prompt, its token count and the budget
@dataclass(frozen=True)
class Selection:
    kept: tuple
    prompt: str
    prompt_tokens: int
    budget: int


def select_under_budget(question: str, chunks: Sequence[str], scores: Sequence[float],
                        budget: int, build_prompt: Callable, count_tokens: Callable) -> Selection:
    """Keep the best-scored paragraphs that still fit in `budget` prompt tokens.

    Paragraphs are tried from the highest score down (on a tie, the earlier paragraph first). Each one is kept
    if the whole prompt, rebuilt with it, still fits; otherwise it's skipped and the next one is tried. Kept
    paragraphs stay in their original order. Scores can be any numbers (raw MiniLM logits are fine), and no
    gold labels are used. The tokens counted are those of the exact final prompt, instruction and question
    included. The budget is for the prompt only, so leave room for the answer separately. If the prompt with
    no paragraphs is already over budget, it raises an error instead of quietly going over.
    """
    # Check the inputs: a whole-number budget >= 0, and one finite score per paragraph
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

    # Build the prompt from these paragraphs (in original order) and count its tokens
    def render(positions):
        prompt = build_prompt(question, [chunks[i] for i in sorted(positions)])
        n = count_tokens(prompt)
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError('count_tokens must return a nonnegative Python integer')
        return prompt, n

    # Start with no paragraphs, then try them from the best score down and keep each one that still fits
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

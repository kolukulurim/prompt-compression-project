"""Tests for budget_compressor.py: pure Python, no models.

Group members: Madhumita Kolukuluri, Swapnanil Bala and Anupama Kolsur (CS6120, prompt compression on HotpotQA)

    py -3.12 -m pytest -q test_budget_compressor.py

Output: only pytest's pass / fail report (submission/output_tests.txt has ours).
Where it fits: not part of the results; it checks budget_compressor.py.
"""
import unittest
from budget_compressor import select_under_budget


# A toy prompt builder: the question and paragraphs joined with "|" (the tests count tokens as characters)
def prompt(question, chunks):
    return question + '|' + '|'.join(chunks)


# Each test runs select_under_budget with the toy prompt and len() as the token counter
class BudgetTests(unittest.TestCase):
    def select(self, chunks, scores, budget):
        return select_under_budget('Q', chunks, scores, budget, prompt, len)

    # The best-scored paragraph is too long, so it's skipped; the other two fit and keep their order
    def test_skip_long_candidate_and_restore_original_order(self):
        result = self.select(['x' * 100, 'aa', 'bb'], [5, -3, -1], 7)
        self.assertEqual(result.kept, (1, 2))
        self.assertEqual(result.prompt, 'Q|aa|bb')
        self.assertEqual(result.prompt_tokens, 7)

    # Equal (negative) scores: the earlier paragraph wins, and only one fits
    def test_stable_ties_and_signed_logits(self):
        self.assertEqual(self.select(['aa', 'bb'], [-8, -8], 4).kept, (0,))

    # Only the question fits: an empty selection. A budget below even that is an error
    def test_overhead_and_empty_selection(self):
        self.assertEqual(self.select(['abc'], [1], 2).kept, ())
        self.assertEqual(self.select([], [], 2).prompt_tokens, 2)
        with self.assertRaisesRegex(ValueError, 'overhead'):
            self.select([], [], 1)

    # Bad budgets and bad scores are refused
    def test_invalid_inputs(self):
        for budget in [-1, 1.5, True]:
            with self.assertRaises(ValueError):
                self.select([], [], budget)
        for scores in [[], [float('nan')], [float('inf')]]:
            with self.assertRaises(ValueError):
                self.select(['a'], scores, 10)

    # The tokens counted are those of the whole chat prompt, not just the paragraphs
    def test_counts_whole_serialization_with_shared_overhead(self):
        def chat(q, chunks):
            return '<system>rules</system><user>' + q + ''.join(
                f'[{i}] {text}' for i, text in enumerate(chunks, 1)) + '</user><assistant>'
        budget = len(chat('Q', ['a']))
        result = select_under_budget('Q', ['a', 'b'], [2, 1], budget, chat, len)
        self.assertEqual(result.kept, (0,))
        self.assertEqual(result.prompt_tokens, len(result.prompt))
        self.assertLessEqual(result.prompt_tokens, budget)

    # Only the order of the scores matters, not their values (and no gold labels are involved)
    def test_scorer_and_gold_independence(self):
        # This API has no gold/answer parameter. Equal rankings use equal packing.
        a = self.select(['aaa', 'bb', 'c'], [4, 3, 1], 7)
        b = self.select(['aaa', 'bb', 'c'], [-1, -2, -9], 7)
        self.assertEqual(a.kept, b.kept)


if __name__ == '__main__':
    unittest.main()

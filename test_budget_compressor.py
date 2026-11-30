import unittest
from budget_compressor import select_under_budget


def prompt(question, chunks):
    return question + '|' + '|'.join(chunks)


class BudgetTests(unittest.TestCase):
    def select(self, chunks, scores, budget):
        return select_under_budget('Q', chunks, scores, budget, prompt, len)

    def test_skip_long_candidate_and_restore_original_order(self):
        result = self.select(['x' * 100, 'aa', 'bb'], [5, -3, -1], 7)
        self.assertEqual(result.kept, (1, 2))
        self.assertEqual(result.prompt, 'Q|aa|bb')
        self.assertEqual(result.prompt_tokens, 7)

    def test_stable_ties_and_signed_logits(self):
        self.assertEqual(self.select(['aa', 'bb'], [-8, -8], 4).kept, (0,))

    def test_overhead_and_empty_selection(self):
        self.assertEqual(self.select(['abc'], [1], 2).kept, ())
        self.assertEqual(self.select([], [], 2).prompt_tokens, 2)
        with self.assertRaisesRegex(ValueError, 'overhead'):
            self.select([], [], 1)

    def test_invalid_inputs(self):
        for budget in [-1, 1.5, True]:
            with self.assertRaises(ValueError):
                self.select([], [], budget)
        for scores in [[], [float('nan')], [float('inf')]]:
            with self.assertRaises(ValueError):
                self.select(['a'], scores, 10)

    def test_counts_whole_serialization_with_shared_overhead(self):
        def chat(q, chunks):
            return '<system>rules</system><user>' + q + ''.join(
                f'[{i}] {text}' for i, text in enumerate(chunks, 1)) + '</user><assistant>'
        budget = len(chat('Q', ['a']))
        result = select_under_budget('Q', ['a', 'b'], [2, 1], budget, chat, len)
        self.assertEqual(result.kept, (0,))
        self.assertEqual(result.prompt_tokens, len(result.prompt))
        self.assertLessEqual(result.prompt_tokens, budget)

    def test_scorer_and_gold_independence(self):
        # This API has no gold/answer parameter. Equal rankings use equal packing.
        a = self.select(['aaa', 'bb', 'c'], [4, 3, 1], 7)
        b = self.select(['aaa', 'bb', 'c'], [-1, -2, -9], 7)
        self.assertEqual(a.kept, b.kept)


if __name__ == '__main__':
    unittest.main()

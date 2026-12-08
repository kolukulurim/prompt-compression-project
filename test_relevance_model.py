"""Tests for relevance_model.py: the data checks, metrics, settings and the model wrapper.

Group members: Madhumita Kolukuluri, Swapnanil Bala and Anupama Kolsur (CS6120, prompt compression on HotpotQA)

Offline: no pretrained model is downloaded and nothing is fine-tuned.

    py -3.12 -m pytest -q test_relevance_model.py

Output: only pytest's pass / fail report (submission/output_tests.txt has ours).
Where it fits: not part of the results; it checks relevance_model.py, the shared code of Madhumita's pipeline.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from relevance_model import (RelevancePair, RelevanceClassifier, TrainConfig,
                             add_verified_hard_negatives, load_pairs,
                             relevance_metrics, validate_splits)


# A test pair for "Where was Mira born?": the text "Rome" if relevant, "Paris" if not (unless text is given)
def pair(qid, label, text=None):
    return RelevancePair(qid, 'Where was Mira born?', text or ('Rome' if label else 'Paris'), label)


# Data checks, metrics and settings (no torch needed)
class DataTests(unittest.TestCase):
    # Refused: a question in both train and dev, a duplicate pair, and one id with two question texts
    def test_split_leakage_and_conflicting_pairs_rejected(self):
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_splits([pair('a', 1), pair('a', 0)], [pair('a', 1), pair('a', 0)])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_splits([pair('a', 1), pair('a', 0, 'Rome')], [pair('b', 1), pair('b', 0)])
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            validate_splits([pair('a', 1), RelevancePair('a', 'Different question?', 'Paris', 0)],
                            [pair('b', 1), pair('b', 0)])

    # A reviewed negative is added; unverified, non-training, gold-copying, positive or unexplained ones are refused
    def test_reviewed_negatives_cannot_relabel_gold_or_leak_dev(self):
        train = [pair('a', 1), pair('a', 0)]
        row = dict(qid='a', question=train[0].question, paragraph='Mira visited Rome.',
                   label=0, verified=True, reason='Visit is not birthplace evidence.',
                   reviewer='reviewer-1', category='relationship')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'negatives.jsonl'
            path.write_text(json.dumps(row)+'\n')
            augmented, reviews = add_verified_hard_negatives(train, path)
            self.assertEqual(len(augmented), 3)
            self.assertEqual(len(reviews), 1)
            for changes in [dict(verified=False), dict(qid='dev-only'), dict(paragraph='Rome'),
                            dict(label=1), dict(reason='')]:
                path.write_text(json.dumps({**row, **changes})+'\n')
                with self.assertRaises(ValueError):
                    add_verified_hard_negatives(train, path)

    # A pair file loads, and labels other than the integers 0 and 1 are refused
    def test_jsonl_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pairs.jsonl'
            path.write_text(json.dumps(dict(qid='a',question='Q',paragraph='P',label=1))+'\n')
            self.assertEqual(load_pairs(path)[0].label, 1)
        for label in [2, '0', True, .5]:
            with self.assertRaises(ValueError):
                RelevancePair('a', 'Q', 'P', label)

    # Recall counts gold paragraphs; all-gold@k only counts questions with every gold paragraph kept
    def test_metrics_distinguish_accuracy_from_all_evidence_retained(self):
        pairs = [pair('a', 1, 'bridge'), pair('a', 1, 'answer'), pair('a', 0)]
        metrics = relevance_metrics(pairs, [-1, 3, 2], k=2)
        self.assertEqual(metrics['recall'], .5)
        self.assertEqual(metrics['all_gold_at_k'], 0)
        self.assertEqual(metrics['gold_paragraph_recall_at_k'], .5)
        with self.assertRaises(ValueError):
            relevance_metrics(pairs, [1, float('nan'), 2])

    # Bad training settings are refused
    def test_config_rejects_invalid_values(self):
        for kwargs in [dict(epochs=0), dict(batch_size=0), dict(learning_rate=float('nan')),
                       dict(weight_decay=-1), dict(warmup_fraction=1)]:
            with self.assertRaises(ValueError):
                TrainConfig(**kwargs)


# The model wrapper with a tiny random BERT (skipped without torch and transformers)
@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'torch and transformers required for the offline architecture test')
class ArchitectureTests(unittest.TestCase):
    # Scoring, the truncation settings, the hand-off to budget_compressor, and gradients reaching the model
    def test_pair_encoding_single_logit_loss_gradients_and_budget_handoff(self):
        import torch
        from transformers import BertConfig, BertForSequenceClassification, BatchEncoding
        from budget_compressor import select_under_budget

        class TestTokenizer:
            """Deterministic test double, not an experimental tokenizer."""
            def __call__(self, questions, paragraphs, **kwargs):
                self.kwargs = kwargs
                self.questions, self.paragraphs = questions, paragraphs
                return BatchEncoding({'input_ids': torch.tensor([[2, 4, 3, 5, 3]] * len(questions)),
                                      'attention_mask': torch.ones((len(questions), 5), dtype=torch.long)})

        torch.manual_seed(42)
        model = BertForSequenceClassification(BertConfig(
            vocab_size=12, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, num_labels=1))
        tokenizer = TestTokenizer()
        classifier = RelevanceClassifier(model, tokenizer, max_length=256)
        paragraphs = ['Title A. Mira was born in Rome.', 'Title B. Mira visited Paris.']
        scores = classifier.score('Where was Mira born?', paragraphs, batch_size=1)
        self.assertEqual(len(scores), 2)
        self.assertEqual(tokenizer.kwargs['truncation'], 'only_second')
        self.assertEqual(tokenizer.kwargs['max_length'], 256)
        self.assertEqual(classifier.score('Q', []), [])
        selected = select_under_budget('Q', paragraphs, scores, 100,
                                        lambda q, ps: q+' '+ ' '.join(ps), len)
        self.assertLessEqual(selected.prompt_tokens, 100)
        # Check the training objective reaches encoder weights, without an optimizer update.
        classifier.model.train()
        enc = classifier.encode(['Q', 'Q'], paragraphs)
        logits = classifier.model(**enc).logits.reshape(-1)
        loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0))(
            logits, torch.tensor([1., 0.]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.bert.embeddings.word_embeddings.weight.grad)
        self.assertIsNotNone(model.classifier.weight.grad)


if __name__ == '__main__':
    unittest.main()

"""Tests for Madhumita's hard-negative pipeline: export, mining, weighting, evaluation and the training loop.

Group members: Madhumita Kolukuluri, Swapnanil Bala and Anupama Kolsur (CS6120, prompt compression on HotpotQA)

Everything runs offline on one tiny made-up question; no pretrained model or dataset is downloaded.

    py -3.12 -m pytest -q test_hard_negative_pipeline.py

Output: only pytest's pass / fail report (submission/output_tests.txt has ours).
Where it fits: not part of the results; it checks steps 1 to 5 of Madhumita's pipeline before a real run.
"""
import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluate_relevance_classifier import check_evaluation_split, question_type_metrics
from mine_hard_negatives import mine_candidates
from prepare_relevance_data import export_splits, paragraph_rows
from relevance_model import RelevancePair, TrainConfig, hard_negative_weights, load_pairs


# A made-up question with 3 paragraphs: "Mira" is gold, "Travel" a convincing distractor, "Animals" an easy one
def example(qid):
    return {'id': qid, 'question': 'Where was Mira born?', 'type': 'bridge',
            'supporting_facts': {'title': ['Mira'], 'sent_id': [0]},
            'context': {'title': ['Mira', 'Travel', 'Animals'],
                        'sentences': [['Mira was born in Rome.'],
                                      ['Mira visited Rome.'], ['Penguins live in Antarctica.']]}}


# The data steps (export, mining, weighting) and the evaluation script's split checks
class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    # The made-up question as training pairs
    def training_pairs(self):
        return [RelevancePair(row['qid'], row['question'], row['paragraph'], row['label'])
                for row in paragraph_rows(example('train'))]

    # Write mined candidates to a temporary file, as mine_hard_negatives.py would
    def save_candidates(self, rows):
        path = self.root / 'candidates.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        return path

    # The export uses the notebook's "Title. sentences" format, and one question can't be in two splits
    def test_export_matches_original_paragraph_format_and_blocks_overlap(self):
        output = self.root / 'pairs'
        counts = export_splits({'train': [example('train')], 'dev': [example('dev')],
                                'test': [example('test')]}, output)
        self.assertEqual(counts['train']['pairs'], 3)
        pairs = load_pairs(output / 'train.jsonl')
        self.assertEqual(pairs[0].paragraph, 'Mira. Mira was born in Rome.')
        self.assertEqual([p.label for p in pairs], [1, 0, 0])
        with self.assertRaisesRegex(ValueError, 'duplicated'):
            export_splits({'train': [example('same')], 'test': [example('same')]}, self.root / 'bad')

    # Without a checkpoint, mining picks the distractor sharing the most words, marked unreviewed, the same every time
    def test_mining_uses_negatives_and_never_claims_human_verification(self):
        pairs = self.training_pairs()
        rows = mine_candidates(pairs, question_limit=1, per_question=1)
        self.assertEqual(rows[0]['paragraph'], pairs[1].paragraph)
        self.assertEqual(rows[0]['label'], 0)
        self.assertEqual(rows[0]['review_status'], 'unreviewed')
        self.assertNotIn('verified', rows[0])
        self.assertEqual(rows, mine_candidates(pairs, question_limit=1, per_question=1))

    # With a scorer, the highest-scored distractor is picked, and only it gets the extra weight
    def test_checkpoint_scores_choose_hardest_negative_in_original_training_only(self):
        class Scorer:
            def score(self, question, paragraphs):
                return [5.0, 2.0, 9.0]
        pairs = self.training_pairs()
        rows = mine_candidates(pairs, question_limit=1, classifier=Scorer())
        self.assertEqual(rows[0]['paragraph'], pairs[2].paragraph)
        weights, selected = hard_negative_weights(pairs, self.save_candidates(rows), weight=3)
        self.assertEqual(weights, [1.0, 1.0, 3])
        self.assertEqual(len(pairs), 3)
        self.assertEqual(len(selected), 1)

    # The random control covers the same questions with the same number of picks
    def test_random_control_has_same_question_coverage_and_size(self):
        pairs = self.training_pairs()
        pairs += [RelevancePair('train-2', p.question, p.paragraph, p.label) for p in pairs]
        hard = mine_candidates(pairs, question_limit=2)
        random_rows = mine_candidates(pairs, question_limit=2, strategy='random')
        self.assertEqual([r['qid'] for r in hard], [r['qid'] for r in random_rows])
        self.assertEqual(len(hard), len(random_rows))
        self.assertTrue(all(row['label'] == 0 for row in random_rows))

    # Edited, leaked or badly reviewed candidates are refused, and so are duplicates and all-rejected files
    def test_mined_weights_reject_gold_leakage_and_edits(self):
        pairs = self.training_pairs()
        row = mine_candidates(pairs, question_limit=1)[0]
        for change in [{'qid': 'dev'}, {'paragraph': pairs[0].paragraph},
                       {'question': 'Edited question'}, {'label': 1},
                       {'review_status': 'keep'}, {'review_status': 'unknown'}]:
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    hard_negative_weights(pairs, self.save_candidates([{**row, **change}]))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            hard_negative_weights(pairs, self.save_candidates([row, row]))
        with self.assertRaisesRegex(ValueError, 'No usable'):
            hard_negative_weights(pairs, self.save_candidates([{**row, 'review_status': 'reject'}]))

    # The evaluation script refuses questions the checkpoint trained on, or that picked its best epoch
    def test_split_manifest_blocks_train_and_dev_in_test_evaluation(self):
        checkpoint = self.root / 'best'
        checkpoint.mkdir()
        (self.root / 'split_ids.json').write_text(json.dumps({'train': ['train'], 'dev': ['dev']}))
        with self.assertRaisesRegex(ValueError, 'training'):
            check_evaluation_split(self.training_pairs(), checkpoint, 'test')
        dev = [RelevancePair('dev', 'Q', 'P', 1)]
        self.assertTrue(check_evaluation_split(dev, checkpoint, 'dev'))
        with self.assertRaisesRegex(ValueError, 'dev split'):
            check_evaluation_split(dev, checkpoint, 'test')

    # The metrics per question type come from the pair file's type field
    def test_question_type_breakdown_uses_export_metadata(self):
        pairs = self.training_pairs()
        output = self.root / 'export'
        export_splits({'test': [example('train')]}, output)
        metrics = question_type_metrics(pairs, [3, 1, -1], output / 'test.jsonl', [2])
        self.assertEqual(metrics['bridge']['2']['all_gold_at_k'], 1)


# The model, the loss and the training loop, with tiny random models (skipped without torch)
@unittest.skipUnless(importlib.util.find_spec('torch'), 'torch required for objective checks')
class ObjectiveTests(unittest.TestCase):
    # Save and reload a tiny model, then run the evaluation script on it end to end
    @unittest.skipUnless(importlib.util.find_spec('transformers'), 'transformers required')
    def test_real_local_checkpoint_roundtrip_and_evaluation_cli(self):
        import torch
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
        from evaluate_relevance_classifier import main as evaluate_main
        from relevance_model import RelevanceClassifier

        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vocab_folder = root / 'tokenizer'
            vocab_folder.mkdir()
            words = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'mira', 'was',
                     'born', 'in', 'rome', 'where', '?', '.']
            (vocab_folder / 'vocab.txt').write_text('\n'.join(words) + '\n')
            tokenizer = BertTokenizer.from_pretrained(vocab_folder, local_files_only=True)
            model = BertForSequenceClassification(BertConfig(
                vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
                num_attention_heads=2, intermediate_size=32, num_labels=1))
            classifier = RelevanceClassifier(model, tokenizer, max_length=32)
            checkpoint = root / 'run' / 'best'
            classifier.save(checkpoint)
            loaded = RelevanceClassifier.from_pretrained(checkpoint)
            self.assertEqual(loaded.max_length, 32)
            paragraphs = ['Mira was born in Rome.', 'Mira enjoys painting.']
            self.assertEqual(classifier.score('Where was Mira born?', paragraphs),
                             loaded.score('Where was Mira born?', paragraphs))
            (checkpoint.parent / 'split_ids.json').write_text(json.dumps({'train': ['train'], 'dev': ['dev']}))
            export_splits({'test': [example('test')]}, root / 'pairs')
            command = ['evaluate_relevance_classifier.py', '--checkpoint', str(checkpoint),
                       '--pairs', str(root / 'pairs' / 'test.jsonl'), '--split', 'test',
                       '--output-dir', str(root / 'report'), '--batch-size', '2']
            with patch('sys.argv', command), redirect_stdout(StringIO()):
                evaluate_main()
            report = json.loads((root / 'report' / 'metrics.json').read_text())
            self.assertTrue(report['split_ids_checked'])
            self.assertEqual(report['questions'], 1)
            self.assertIn('bridge', report['by_question_type'])
            self.assertEqual(len((root / 'report' / 'scores.jsonl').read_text().splitlines()), 3)

    # All weights 1 give exactly the ordinary loss and gradients
    def test_all_one_weights_preserve_loss_and_gradients(self):
        import torch
        logits = torch.tensor([1., -2., .5], requires_grad=True)
        labels = torch.tensor([1., 0., 0.])
        original = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=torch.tensor(2.))
        per_pair = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=torch.tensor(2.), reduction='none')
        new = (per_pair * torch.ones(3)).mean()
        self.assertEqual(original.item(), new.item())
        a = torch.autograd.grad(original, logits, retain_graph=True)[0]
        b = torch.autograd.grad(new, logits)[0]
        self.assertTrue(torch.equal(a, b))

    # Weight 3 on one pair triples only that pair's gradient
    def test_hard_weight_only_increases_selected_negative_gradient(self):
        import torch
        logits = torch.tensor([1., -2., .5], requires_grad=True)
        labels = torch.tensor([1., 0., 0.])
        losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction='none')
        base = torch.autograd.grad(losses.mean(), logits, retain_graph=True)[0]
        weighted = torch.autograd.grad((losses * torch.tensor([1., 3., 1.])).mean(), logits)[0]
        self.assertAlmostEqual(weighted[1].item(), 3 * base[1].item())
        self.assertEqual(weighted[0].item(), base[0].item())
        self.assertEqual(weighted[2].item(), base[2].item())

    def test_training_loop_records_best_checkpoint_without_updating_a_model(self):
        """Run the training loop with an optimizer that changes nothing, to check its bookkeeping (no real training)."""
        import torch
        from relevance_model import RelevanceClassifier, fit

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(.1))
                self.config = SimpleNamespace(num_labels=1)

            def forward(self, input_ids):
                return SimpleNamespace(logits=input_ids.float() * self.weight)

        class Tokenizer:
            def __call__(self, questions, paragraphs, **kwargs):
                class Encoded(dict):
                    def to(self, device):
                        return {key: value.to(device) for key, value in self.items()}
                return Encoded(input_ids=torch.ones(len(questions), 1))

        class NoUpdateOptimizer:
            def __init__(self, parameters, lr, weight_decay):
                self.parameters = list(parameters)
                self.param_groups = [{'lr': lr}]

            def zero_grad(self, set_to_none):
                for parameter in self.parameters:
                    parameter.grad = None

            def step(self):
                pass

        train = [RelevancePair('train', 'Q', 'positive', 1), RelevancePair('train', 'Q', 'negative', 0)]
        dev = [RelevancePair('dev', 'Q', 'positive', 1), RelevancePair('dev', 'Q', 'negative', 0)]
        classifier = RelevanceClassifier(Model(), Tokenizer())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            with patch('torch.optim.AdamW', NoUpdateOptimizer), patch.object(classifier, 'save') as save:
                history = fit(classifier, train, dev, output, TrainConfig(epochs=2, batch_size=2), [1., 3.])
            self.assertEqual(len(history), 2)
            self.assertEqual(save.call_count, 1)  # Equal epochs do not replace the first winner.
            self.assertAlmostEqual(classifier.model.weight.item(), .1)
            report = json.loads((output / 'training_report.json').read_text())
            self.assertEqual(report['weighted_pairs'], 1)
            self.assertEqual(json.loads((output / 'best_epoch.json').read_text())['epoch'], 1)
            with self.assertRaises(FileExistsError):
                fit(classifier, train, dev, output)


if __name__ == '__main__':
    unittest.main()

"""Score a saved MiniLM on the dev or test pairs and report how well it ranks the paragraphs.

Group members: Madhumita Kolukuluri, Swapnanil Bala and Anupama Kolsur (CS6120, prompt compression on HotpotQA)

No training and no answering LLM: this only measures the relevance model (accuracy, precision, recall and "all
gold in top-k" for each k, overall and per question type). If the checkpoint recorded its split, it refuses
questions the model was trained on. It writes metrics.json and one logit per pair (scores.jsonl) to a new folder.

Output: metrics.json and scores.jsonl in a new --output-dir (ours: results/r8_hard_negatives_dev/ and _test/).
Where it fits: step 4 of Madhumita's hard-negative pipeline, right after train_relevance_classifier.py.
"""
# Example (as in the README):
#   py -3.12 evaluate_relevance_classifier.py --checkpoint models/minilm-hard-negatives/best \
#       --pairs data/model_pairs/test.jsonl --split test --output-dir results/r8_hard_negatives_test --device cuda
import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from relevance_model import RelevanceClassifier, load_pairs, relevance_metrics, score_pairs
from train_relevance_classifier import file_sha256


# Refuse questions the checkpoint trained on, or (for test) used to pick its best epoch.
# Returns False when the checkpoint has no record of its split, so nothing could be checked.
def check_evaluation_split(pairs, checkpoint, split):
    path = Path(checkpoint).parent / 'split_ids.json'
    if not path.is_file():
        return False  # Older checkpoints do not record split IDs.
    saved = json.loads(path.read_text(encoding='utf-8'))
    ids = {p.qid for p in pairs}
    if ids & set(saved['train']):
        raise ValueError('Evaluation questions overlap this checkpoint\'s training split')
    if split == 'test' and ids & set(saved['dev']):
        raise ValueError('Test questions overlap the checkpoint-selection dev split')
    return True


def question_type_metrics(pairs, scores, pair_path, ks):
    """The same metrics per question type (bridge / comparison), read from the pair file (never a model input)."""
    types = {}
    for line in Path(pair_path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            question_type = row.get('type', row.get('question_type'))
            if question_type:
                if row['qid'] in types and types[row['qid']] != question_type:
                    raise ValueError('Inconsistent question types in pair export')
                types[row['qid']] = question_type
    results = {}
    for question_type in sorted(set(types.values())):
        indices = [i for i, p in enumerate(pairs) if types.get(p.qid) == question_type]
        subset = [pairs[i] for i in indices]
        subset_scores = [scores[i] for i in indices]
        results[question_type] = {
            str(k): relevance_metrics(subset, subset_scores, k) for k in ks
        }
    return results


# Score every pair, then save the metrics and the per-pair logits
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--pairs', required=True)
    parser.add_argument('--split', choices=['dev', 'test'], required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--ks', type=int, nargs='+', default=[2, 3, 4, 5])
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default=None,
                        help='default: cuda when available, else cpu')
    args = parser.parse_args()
    output = Path(args.output_dir)
    if output.exists():
        parser.error('--output-dir must be a NEW directory')
    if args.batch_size < 1 or not args.ks or min(args.ks) < 1:
        parser.error('Batch size and k values must be positive')
    if not Path(args.checkpoint).is_dir():
        parser.error('--checkpoint must be an existing local checkpoint directory')
    if args.device is None:  # default: the GPU when there is one
        import torch
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pairs = load_pairs(args.pairs)
    split_checked = check_evaluation_split(pairs, args.checkpoint, args.split)
    classifier = RelevanceClassifier.from_pretrained(args.checkpoint, device=args.device)
    import torch
    if args.device == 'cuda':
        torch.cuda.synchronize()
    # Time only the scoring (the synchronize calls make sure the GPU work has really finished)
    start = perf_counter()
    scores, loss = score_pairs(classifier, pairs, args.batch_size)
    if args.device == 'cuda':
        torch.cuda.synchronize()
    elif args.device == 'mps':
        torch.mps.synchronize()
    elapsed = perf_counter() - start
    report = {
        'checkpoint': args.checkpoint, 'pairs': args.pairs, 'split': args.split,
        'pair_file_sha256': file_sha256(args.pairs),
        'split_ids_checked': split_checked, 'questions': len({p.qid for p in pairs}),
        'paragraph_pairs': len(pairs), 'loss': loss, 'scoring_seconds': elapsed,
        'metrics': {str(k): relevance_metrics(pairs, scores, k) for k in args.ks},
        'by_question_type': question_type_metrics(pairs, scores, args.pairs, args.ks),
        'note': 'Paragraph relevance metrics, NOT downstream answer accuracy.',
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    # One line per pair: question id, the paragraph's number within its question, label and logit
    indices = defaultdict(int)
    with (output / 'scores.jsonl').open('x', encoding='utf-8') as stream:
        for pair, score in zip(pairs, scores):
            row = {'qid': pair.qid, 'paragraph_index': indices[pair.qid],
                   'label': pair.label, 'logit': score}
            stream.write(json.dumps(row) + '\n')
            indices[pair.qid] += 1
    print(json.dumps(report, indent=2))
    if not split_checked:
        print('Split overlap could not be checked: this older checkpoint has no split manifest.')


if __name__ == '__main__':
    main()

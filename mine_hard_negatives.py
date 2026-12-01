"""Select difficult existing training distractors; never fabricate annotations."""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from relevance_model import RelevanceClassifier, load_pairs


def word_overlap(question, paragraph):
    """Simple candidate fallback, not a learned relevance score or BM25."""
    question_words = set(re.findall(r'\w+', question.lower()))
    paragraph_words = set(re.findall(r'\w+', paragraph.lower()))
    return len(question_words & paragraph_words) / max(1, len(question_words))


def mine_candidates(pairs, question_limit=200, per_question=1, seed=42, classifier=None,
                    strategy='hard'):
    if question_limit < 1 or per_question < 1:
        raise ValueError('question_limit and per_question must be positive')
    if strategy not in ('hard', 'random'):
        raise ValueError('strategy must be hard or random')
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair.qid].append(pair)
    question_ids = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(question_ids)
    candidates = []
    for qid in question_ids[:question_limit]:
        group = groups[qid]
        paragraphs = [pair.paragraph for pair in group]
        question = group[0].question
        if strategy == 'random':
            scores = [None] * len(group)
        elif classifier is None:
            scores = [word_overlap(question, paragraph) for paragraph in paragraphs]
        else:
            scores = classifier.score(question, paragraphs)
        # Labels identify which candidates are distractors; never feed labels to the scorer.
        negatives = [i for i, pair in enumerate(group) if pair.label == 0]
        if strategy == 'random':
            rng.shuffle(negatives)
        else:
            negatives.sort(key=lambda i: (-scores[i], i))
        supporting = [pair.paragraph for pair in group if pair.label == 1]
        if not supporting:
            raise ValueError('Every training question needs annotated supporting evidence')
        for i in negatives[:per_question]:
            candidates.append({
                'qid': qid, 'question': question, 'paragraph': paragraphs[i], 'label': 0,
                'mining_score': scores[i],
                'mining_method': ('random_distractor' if strategy == 'random' else
                                  ('classifier' if classifier else 'lexical_overlap')),
                'supporting_paragraphs': supporting,
                'review_status': 'unreviewed', 'reviewer': '', 'reason': '',
            })
    if not candidates:
        raise ValueError('No negative candidates found')
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-pairs', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--checkpoint', help='Local baseline checkpoint trained on TRAIN only')
    parser.add_argument('--questions', type=int, default=20000)
    parser.add_argument('--per-question', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--strategy', choices=['hard', 'random'], default='hard')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default=None,
                        help='default: cuda when available, else cpu')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error('Choose a new output file; an existing review file will not be overwritten')
    if args.questions < 1 or args.per_question < 1:
        parser.error('--questions and --per-question must be positive')
    if args.strategy == 'random' and args.checkpoint:
        parser.error('Random control does not use a checkpoint; leave --checkpoint out')
    train = load_pairs(args.train_pairs)
    classifier = None
    if args.checkpoint:
        if not Path(args.checkpoint).is_dir():
            parser.error('--checkpoint must be an existing local checkpoint directory')
        if args.device is None:  # default: the GPU when there is one
            import torch
            args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        classifier = RelevanceClassifier.from_pretrained(args.checkpoint, device=args.device)
    rows = mine_candidates(train, args.questions, args.per_question, args.seed, classifier, args.strategy)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'Wrote {len(rows)} training-only candidates to {output}')
    print('These use original negative labels; they are not manually verified examples.')


if __name__ == '__main__':
    main()

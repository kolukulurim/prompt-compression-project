"""Find the most convincing distractor of training questions (a "hard negative") for Madhumita's training.

Group members: Madhumita Kolukuluri, Swapnanil Bala and Anupama Kolsur (CS6120, prompt compression on HotpotQA)

A hard negative is a paragraph that isn't gold but that the model finds very relevant: the mistakes most worth
practising on. For each of N random training questions, this picks the distractor the given MiniLM scores
highest. Without a checkpoint it falls back to the one sharing the most words with the question, and --strategy
random picks a random distractor instead, as a control. It only picks from the dataset's own distractors and
never changes a label. train_relevance_classifier.py --mined-hard-negatives reads the output file.

Output: one JSONL file of mined hard negatives (ours: data/hard_negatives_20k.jsonl, 19,943 rows).
Where it fits: step 2 of Madhumita's pipeline, after prepare_relevance_data.py and before
train_relevance_classifier.py.
"""
# Example (as in the README):
#   py -3.12 mine_hard_negatives.py --train-pairs data/model_pairs/train.jsonl --output data/hard_negatives_20k.jsonl \
#       --checkpoint models/minilm-hotpotqa-best --questions 20000 --device cuda
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from relevance_model import RelevanceClassifier, load_pairs


def word_overlap(question, paragraph):
    """Share of the question's words that also appear in the paragraph (the fallback without a checkpoint)."""
    question_words = set(re.findall(r'\w+', question.lower()))
    paragraph_words = set(re.findall(r'\w+', paragraph.lower()))
    return len(question_words & paragraph_words) / max(1, len(question_words))


# For each of question_limit random training questions: its per_question hardest distractors, as review rows
def mine_candidates(pairs, question_limit=200, per_question=1, seed=42, classifier=None,
                    strategy='hard'):
    if question_limit < 1 or per_question < 1:
        raise ValueError('question_limit and per_question must be positive')
    if strategy not in ('hard', 'random'):
        raise ValueError('strategy must be hard or random')
    # Group the pairs by question, then shuffle the questions with a fixed seed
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
        # Score every paragraph of the question (labels are never used for scoring)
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
            negatives.sort(key=lambda i: (-scores[i], i))  # hardest first; on a tie, the earlier paragraph
        supporting = [pair.paragraph for pair in group if pair.label == 1]
        if not supporting:
            raise ValueError('Every training question needs annotated supporting evidence')
        # Save each pick with its question and gold paragraphs, so a person can review it later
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


# Load the training pairs (and the checkpoint, if given), mine, and write the candidates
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

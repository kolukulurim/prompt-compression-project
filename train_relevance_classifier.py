"""Explicit baseline/proposed training command; --validate-only loads no model."""
import argparse
import hashlib
import json
from pathlib import Path

from relevance_model import (RelevanceClassifier, TrainConfig, add_verified_hard_negatives,
                             fit, hard_negative_weights, load_pairs, validate_splits)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-pairs', required=True)
    parser.add_argument('--dev-pairs', required=True)
    parser.add_argument('--hard-negatives', help='Optional reviewed training-only JSONL')
    parser.add_argument('--mined-hard-negatives', help='Original training distractors to emphasize')
    parser.add_argument('--hard-negative-weight', type=float, default=3.0)
    parser.add_argument('--output-dir', help='New checkpoint directory, required for actual training')
    parser.add_argument('--base-model', default='cross-encoder/ms-marco-MiniLM-L-6-v2')
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--warmup-fraction', type=float, default=0.1)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--selection-k', type=int, default=2)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default=None,
                        help='default: cuda when available, else cpu')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if args.max_length < 8:
        parser.error('--max-length must be at least 8')
    if args.hard_negatives and args.mined_hard_negatives:
        parser.error('Choose either reviewed augmentation or mined reweighting for one run')
    config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size,
                         learning_rate=args.learning_rate, seed=args.seed,
                         warmup_fraction=args.warmup_fraction, weight_decay=args.weight_decay,
                         selection_k=args.selection_k)
    train, dev = load_pairs(args.train_pairs), load_pairs(args.dev_pairs)
    validate_splits(train, dev)
    reviews = []
    if args.hard_negatives:
        train, reviews = add_verified_hard_negatives(train, args.hard_negatives)
    sample_weights = None
    mined = []
    if args.mined_hard_negatives:
        sample_weights, mined = hard_negative_weights(train, args.mined_hard_negatives,
                                                     args.hard_negative_weight)
    validate_splits(train, dev)
    print(f'Validated {len(train)} training / {len(dev)} dev pairs; {len(reviews)} reviewed hard negatives')
    if mined:
        print(f'Emphasizing {len(mined)} original distractors with loss weight {args.hard_negative_weight}')
    if args.validate_only:
        return
    if not args.output_dir or Path(args.output_dir).exists():
        parser.error('Actual training requires --output-dir pointing to a NEW directory')
    if args.device is None:  # default: the GPU when there is one
        import torch
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    import torch
    # Set seed before loading a model in case any parameters require initialization.
    torch.manual_seed(args.seed)
    classifier = RelevanceClassifier.from_pretrained(args.base_model, args.max_length, args.device)
    fit(classifier, train, dev, args.output_dir, config, sample_weights=sample_weights)
    provenance = {'base_model': args.base_model, 'device': args.device,
                  'torch_version': torch.__version__, 'hard_negative_count': len(reviews),
                  'mined_count': len(mined),
                  'hard_negative_weight': args.hard_negative_weight if mined else 1.0,
                  'method': 'mined_reweighting' if mined else ('reviewed_augmentation' if reviews else 'standard')}
    for name in ('train_pairs', 'dev_pairs', 'hard_negatives', 'mined_hard_negatives'):
        value = getattr(args, name)
        if value:
            provenance[name] = {'path': value, 'sha256': file_sha256(value)}
    (Path(args.output_dir) / 'input_provenance.json').write_text(json.dumps(provenance, indent=2))
    if reviews:
        (Path(args.output_dir) / 'hard_negative_reviews.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in reviews))
    if mined:
        (Path(args.output_dir) / 'mined_hard_negatives.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in mined), encoding='utf-8')


if __name__ == '__main__':
    main()

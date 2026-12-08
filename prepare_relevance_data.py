"""Export the notebook's train / dev / test questions as pair files for Madhumita's training scripts.

Group members: Madhumita Kolukuluri, Swapnanil Bala and Anupama Kolsur (CS6120, prompt compression on HotpotQA)

It rebuilds exactly the same split as the notebook's Section 3 (same dataset, seed and fractions) and writes one
row per (question, paragraph) pair, in the same text format as the notebook, to train.jsonl, dev.jsonl and
test.jsonl in the output folder, plus split_config.json with the settings. No model is loaded or trained, and
an existing output folder is never overwritten.

Output: train.jsonl, dev.jsonl, test.jsonl and split_config.json in --output-dir (ours: data/model_pairs/).
Where it fits: step 1 of Madhumita's pipeline; every later step reads these files.
"""
# Example (as in the README):
#   py -3.12 prepare_relevance_data.py --output-dir data/model_pairs
import argparse
import json
from pathlib import Path


# One question -> one row per paragraph, in the notebook's format ("Title. sentences"); label 1 = gold
def paragraph_rows(example):
    gold_titles = set(example['supporting_facts']['title'])
    titles = example['context']['title']
    sentences = example['context']['sentences']
    if len(titles) != len(sentences) or not gold_titles.issubset(set(titles)):
        raise ValueError('Context and supporting-title annotations are inconsistent')
    for title, sentence_list in zip(titles, sentences):
        yield {
            'qid': example['id'], 'question': example['question'],
            'paragraph': title + '. ' + ''.join(sentence_list),
            'label': int(title in gold_titles), 'type': example.get('type', ''),
        }


# Write each split to <name>.jsonl, after checking that no question appears twice (within or across splits)
def export_splits(splits, output_dir):
    seen = set()
    for name, questions in splits.items():
        ids = [example['id'] for example in questions]
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError('Question IDs are duplicated within/across splits')
        seen.update(ids)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    for name, questions in splits.items():
        rows = 0
        with (output / f'{name}.jsonl').open('x', encoding='utf-8') as stream:
            for example in questions:
                for row in paragraph_rows(example):
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                    rows += 1
        counts[name] = {'questions': len(questions), 'pairs': rows}
    return counts


# Rebuild the notebook's split and export it
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='data/model_pairs')
    parser.add_argument('--dataset-path', help='Optional saved Hugging Face DatasetDict directory')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sample-frac', type=float, default=1.0)
    parser.add_argument('--test-frac', type=float, default=0.2)
    parser.add_argument('--dev-frac', type=float, default=0.05)
    args = parser.parse_args()
    if not 0 < args.sample_frac <= 1 or not 0 < args.test_frac < 1 or not 0 < args.dev_frac < 1:
        parser.error('sample-frac must be in (0,1]; test-frac and dev-frac must be in (0,1)')
    if Path(args.output_dir).exists():
        parser.error('Choose a NEW output directory to preserve existing split exports')
    import datasets
    dataset = (datasets.load_from_disk(args.dataset_path) if args.dataset_path else
               datasets.load_dataset('hotpotqa/hotpot_qa', 'distractor'))
    # The notebook's split (Section 3): join train + validation, shuffle, take 20% as test, then 5% of the rest as dev
    full = datasets.concatenate_datasets([dataset['train'], dataset['validation']])
    sampled = full.shuffle(seed=args.seed).select(range(int(len(full) * args.sample_frac)))
    outer = sampled.train_test_split(test_size=args.test_frac, seed=args.seed)
    inner = outer['train'].train_test_split(test_size=args.dev_frac, seed=args.seed)
    splits = {'train': inner['train'], 'dev': inner['test'], 'test': outer['test']}
    counts = export_splits(splits, args.output_dir)
    metadata = {
        'dataset': 'hotpotqa/hotpot_qa', 'configuration': 'distractor',
        'datasets_version': datasets.__version__, 'seed': args.seed,
        'sample_frac': args.sample_frac, 'test_frac': args.test_frac, 'dev_frac': args.dev_frac,
        'counts': counts, 'fingerprints': {key: data._fingerprint for key, data in splits.items()},
    }
    (Path(args.output_dir) / 'split_config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata, indent=2))
    print('No model was loaded or trained. Share these exact split exports across experiments.')


if __name__ == '__main__':
    main()

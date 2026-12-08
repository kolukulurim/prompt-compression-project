"""The shared code of Madhumita's hard-negative pipeline: data checks, the MiniLM model, metrics and training.

Group members: Madhumita Kolukuluri, Swapnanil Bala and Anupama Kolsur (CS6120, prompt compression on HotpotQA)

mine_hard_negatives.py, train_relevance_classifier.py and evaluate_relevance_classifier.py all import from here,
so the rules live in one place:

1. Pairs: RelevancePair and the loaders read the pair files and refuse anything that could leak or mislabel data.
2. Hard negatives: reviewed ones are added as new rows, mined ones get extra weight in the loss.
3. Metrics: precision, recall and "all gold in top-k", the same measures as the notebook.
4. The model: RelevanceClassifier wraps the MiniLM cross-encoder (scoring, saving, loading).
5. Training: fit() trains and keeps the epoch with the best dev score.

Importing this module doesn't download a model or start training.

Output: nothing on its own. Through fit() and the model's save(), train_relevance_classifier.py writes the model,
best_epoch.json, training_report.json and split_ids.json.
Where it fits: the shared library of Madhumita's pipeline; steps 2 to 4 import it.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path


# ---- 1. Pairs: reading and checking the data ----

# One (question, paragraph) row with its label (1 = gold); empty text and labels other than 0 / 1 are refused
@dataclass(frozen=True)
class RelevancePair:
    qid: str
    question: str
    paragraph: str  # Includes title, matching the original notebook.
    label: int

    def __post_init__(self):
        if any(not isinstance(v, str) or not v.strip()
               for v in (self.qid, self.question, self.paragraph)):
            raise ValueError('qid, question, and paragraph must be nonempty strings')
        if type(self.label) is not int or self.label not in (0, 1):
            raise ValueError('label must be integer 0 or 1')


def load_pairs(path):
    """Read a pair file (one JSON row per line) and check it. Extra fields, like type, are ignored."""
    pairs = []
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                pairs.append(RelevancePair(**{k: row[k] for k in ('qid', 'question', 'paragraph', 'label')}))
    if not pairs:
        raise ValueError('Pair file is empty')
    validate_groups(pairs)
    return pairs


# Within one file: a question id always has the same question text, and no pair appears twice
def validate_groups(pairs):
    questions, seen = {}, set()
    for pair in pairs:
        if pair.qid in questions and questions[pair.qid] != pair.question:
            raise ValueError('One qid has inconsistent question text')
        questions[pair.qid] = pair.question
        key = (pair.qid, pair.paragraph)
        if key in seen:
            raise ValueError('Duplicate question/paragraph pair')
        seen.add(key)


# Train vs dev: both nonempty, no question in both, both labels present, and every question has gold evidence
def validate_splits(train, dev):
    validate_groups(train)
    validate_groups(dev)
    if not train or not dev:
        raise ValueError('Train and dev must both be nonempty')
    if {p.qid for p in train} & {p.qid for p in dev}:
        raise ValueError('Train/dev question IDs overlap')
    for name, pairs in [('train', train), ('dev', dev)]:
        if {p.label for p in pairs} != {0, 1}:
            raise ValueError(f'{name} must contain positive and negative examples')
        grouped = defaultdict(list)
        for p in pairs:
            grouped[p.qid].append(p)
        if any(not any(p.label for p in group) for group in grouped.values()):
            raise ValueError(f'Every {name} question needs annotated positive evidence')


# ---- 2. Hard negatives ----

def add_verified_hard_negatives(train, path):
    """Add hand-reviewed extra negatives to the training pairs, as new rows.

    Each one must belong to a training question, be labelled 0, be marked verified, and say who reviewed it,
    why, and what kind of negative it is. Nothing is guessed: a paragraph isn't a negative just because it
    says "not" or has a different date; the reviewer decides whether it really fails to answer the question.
    """
    questions = {p.qid: p.question for p in train}
    seen = {(p.qid, p.paragraph) for p in train}
    result, review_records = list(train), []
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            pair = RelevancePair(**{k: row[k] for k in ('qid', 'question', 'paragraph', 'label')})
            if pair.qid not in questions or questions[pair.qid] != pair.question:
                raise ValueError('Hard negative must match an existing training question')
            if pair.label != 0 or row.get('verified') is not True:
                raise ValueError('Hard negatives need label=0 and verified=true')
            for field in ('reason', 'reviewer', 'category'):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f'Hard negative needs a nonempty {field}')
            key = (pair.qid, pair.paragraph)
            if key in seen:
                raise ValueError('Hard negative duplicates an existing pair; do not relabel gold evidence')
            seen.add(key)
            result.append(pair)
            review_records.append(row)
    if not review_records:
        raise ValueError('Hard-negative file is empty')
    return result, review_records


def hard_negative_weights(train, path, weight=3.0):
    """Give the mined distractors extra weight in the loss (3x by default), without adding rows.

    Each candidate must be an original training distractor (dataset label 0); mining doesn't make it
    human-verified. Candidates marked 'reject' in a review stay in the file but get no extra weight.
    Returns one weight per training pair and the candidates that got the extra weight.
    """
    if not isfinite(weight) or weight <= 1:
        raise ValueError('Hard-negative weight must be finite and greater than 1')
    positions = {(pair.qid, pair.paragraph): i for i, pair in enumerate(train)}
    weights = [1.0] * len(train)
    selected, seen = [], set()
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row['qid'], row['paragraph'])
            if key not in positions:
                raise ValueError(f'Candidate on line {number} is not an original training pair')
            pair = train[positions[key]]
            if (pair.question != row['question'] or pair.label != 0
                    or type(row.get('label')) is not int or row['label'] != 0):
                raise ValueError('Mined candidates must match original training questions and negative labels')
            if key in seen:
                raise ValueError('Duplicate mined candidate')
            seen.add(key)
            status = row.get('review_status', 'unreviewed')
            if status not in ('unreviewed', 'keep', 'reject'):
                raise ValueError('review_status must be unreviewed, keep, or reject')
            if status == 'reject':
                continue
            if status == 'keep':
                if not row.get('reviewer', '').strip() or not row.get('reason', '').strip():
                    raise ValueError('Reviewed keep decisions need a reviewer and reason')
            weights[positions[key]] = weight
            selected.append(row)
    if not selected:
        raise ValueError('No usable mined hard negatives')
    return weights, selected


# ---- 3. Metrics ----

def relevance_metrics(pairs, scores, k=2):
    """Accuracy, precision, recall and F1 (relevant = logit >= 0), plus all_gold_at_k: the share of questions
    whose gold paragraphs are all in the top k, like the notebook's recall_at_k."""
    if len(pairs) != len(scores) or not pairs or type(k) is not int or k < 1:
        raise ValueError('Need nonempty pairs, matching scores, and positive k')
    if not all(isfinite(float(s)) for s in scores):
        raise ValueError('Scores must be finite')
    tp = fp = fn = correct = 0
    grouped = defaultdict(list)
    for i, (p, score) in enumerate(zip(pairs, scores)):
        pred = float(score) >= 0  # logit >= 0 means probability >= 0.5
        if pred and p.label == 1:
            tp += 1
        elif pred and p.label == 0:
            fp += 1
        elif not pred and p.label == 1:
            fn += 1
        if pred == bool(p.label):
            correct += 1
        grouped[p.qid].append(i)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    all_kept, recalls = [], []
    for indices in grouped.values():
        gold = {i for i in indices if pairs[i].label}
        if not gold:
            raise ValueError('Ranking evaluation requires positive evidence for every question')
        kept = set(sorted(indices, key=lambda i: (-float(scores[i]), i))[:k])  # the k best (ties: the earlier one)
        all_kept.append(gold <= kept)
        recalls.append(len(gold & kept) / len(gold))
    return dict(accuracy=correct / len(pairs), precision=precision, recall=recall,
                f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                all_gold_at_k=sum(all_kept) / len(all_kept),
                gold_paragraph_recall_at_k=sum(recalls) / len(recalls), k=k)


# ---- 4. The model ----

class RelevanceClassifier:
    """The MiniLM cross-encoder: one relevance logit per (question, paragraph).

    The model and tokenizer are passed in, so the tests can use tiny offline stand-ins.
    """

    def __init__(self, model, tokenizer, max_length=256, device='cpu'):
        import torch
        if type(max_length) is not int or max_length < 8:
            raise ValueError('max_length must be at least 8')
        if model.config.num_labels != 1:
            raise ValueError('Expected a binary classifier with one output logit')
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.max_length = max_length

    # Load a saved model. Its max length comes from relevance_config.json (our scripts) or best_run.json (the notebook)
    @classmethod
    def from_pretrained(cls, path='cross-encoder/ms-marco-MiniLM-L-6-v2',
                        max_length=None, device='cpu'):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        metadata = Path(path) / 'relevance_config.json'
        config = json.loads(metadata.read_text()) if metadata.is_file() else {}
        best_run = Path(path) / 'best_run.json'  # a checkpoint saved by the notebook
        if 'max_length' not in config and best_run.is_file():
            config['max_length'] = int(json.loads(best_run.read_text())['MAX_LENGTH'])
        return cls(AutoModelForSequenceClassification.from_pretrained(path),
                   AutoTokenizer.from_pretrained(path),
                   max_length=max_length if max_length is not None else config.get('max_length', 256),
                   device=device)

    # Tokenize (question, paragraph) pairs; only the paragraph is cut at max_length
    def encode(self, questions, paragraphs):
        if len(questions) != len(paragraphs):
            raise ValueError('Need one question per paragraph')
        return self.tokenizer(list(questions), list(paragraphs), padding=True,
                              truncation='only_second', max_length=self.max_length,
                              return_tensors='pt').to(self.device)

    def score(self, question, paragraphs, batch_size=32):
        """Score one question's paragraphs: raw logits, in the same order. No labels needed."""
        import torch
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be positive')
        if not isinstance(question, str) or not question.strip():
            raise ValueError('question must be nonempty text')
        if isinstance(paragraphs, str):
            raise ValueError('paragraphs must be a sequence of paragraphs, not one string')
        if any(not isinstance(p, str) or not p.strip() for p in paragraphs):
            raise ValueError('paragraphs must contain nonempty text')
        self.model.eval()
        scores = []
        with torch.inference_mode():
            for start in range(0, len(paragraphs), batch_size):
                chunk = paragraphs[start:start + batch_size]
                enc = self.encode([question] * len(chunk), chunk)
                scores.extend(self.model(**enc).logits.reshape(-1).float().cpu().tolist())
        return scores

    # Save the model, the tokenizer and the max length
    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / 'relevance_config.json').write_text(json.dumps({'max_length': self.max_length}, indent=2))


# ---- 5. Training ----

# Training settings, with the same defaults as the notebook; bad values are refused right away
@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 4
    batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_fraction: float = 0.1
    seed: int = 42
    selection_k: int = 2

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (self.epochs, self.batch_size, self.selection_k)):
            raise ValueError('epochs, batch_size, and selection_k must be positive')
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError('learning_rate must be finite and positive')
        if not isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError('weight_decay must be finite and nonnegative')
        if not 0 <= self.warmup_fraction < 1:
            raise ValueError('warmup_fraction must be in [0,1)')


def score_pairs(classifier, pairs, batch_size=32):
    """Score every pair of a file (any mix of questions), in file order. Also returns the mean loss."""
    import torch
    if not pairs or type(batch_size) is not int or batch_size < 1:
        raise ValueError('Evaluation needs nonempty pairs and a positive batch size')
    classifier.model.eval()
    scores, loss_sum = [], 0.0
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start:start + batch_size]
            enc = classifier.encode([p.question for p in chunk], [p.paragraph for p in chunk])
            logits = classifier.model(**enc).logits.reshape(-1).float()
            labels = torch.tensor([p.label for p in chunk], dtype=torch.float32, device=classifier.device)
            loss_sum += torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction='sum').item()
            scores.extend(logits.cpu().tolist())
    return scores, loss_sum / len(pairs)


# Metrics plus loss on a set of pairs (used on dev after every epoch)
def evaluate(classifier, pairs, batch_size=32, k=2):
    scores, loss = score_pairs(classifier, pairs, batch_size)
    return {**relevance_metrics(pairs, scores, k), 'loss': loss}


def fit(classifier, train, dev, output_dir, config=TrainConfig(), sample_weights=None):
    """Train the model and save the epoch with the best dev score to output_dir/best (dev only, never test).

    output_dir must be new, so a teammate's model is never overwritten. After training, load output_dir/best:
    that's the best epoch, which isn't always the last one. sample_weights gives each training pair its weight
    in the loss (all 1 = ordinary training).
    """
    import math
    import random
    import torch
    from tqdm.auto import tqdm
    validate_splits(train, dev)
    if sample_weights is None:
        sample_weights = [1.0] * len(train)
    if len(sample_weights) != len(train) or any(
            not isfinite(w) or w <= 0 for w in sample_weights):
        raise ValueError('Need a finite positive weight for every training pair')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'split_ids.json').write_text(json.dumps({
        'train': sorted({p.qid for p in train}), 'dev': sorted({p.qid for p in dev})
    }), encoding='utf-8')
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if classifier.device.type == 'cuda':
        torch.cuda.manual_seed_all(config.seed)
    # Relevant pairs count (negatives / positives) times in the loss, like pos_weight in the notebook
    positives = sum(p.label for p in train)
    positive_weight = (len(train) - positives) / positives
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, device=classifier.device), reduction='none')
    optimizer = torch.optim.AdamW(classifier.model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    steps_per_epoch = math.ceil(len(train) / config.batch_size)
    total_steps = steps_per_epoch * config.epochs
    warmup = max(1, int(total_steps * config.warmup_fraction)) if config.warmup_fraction else 0
    rng = random.Random(config.seed)
    history = []
    best_key = None
    step = 0
    # Each epoch: shuffle, train batch by batch, then score dev and save the model if it's the best so far
    for epoch in range(config.epochs):
        classifier.model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        total_loss = 0.0
        batches = tqdm(range(0, len(train), config.batch_size),
                       desc=f'Epoch {epoch + 1}/{config.epochs}', unit='batch')
        for start in batches:
            batch_indices = order[start:start + config.batch_size]
            chunk = [train[i] for i in batch_indices]
            # Set LR explicitly before each update: linear warm-up, then decay.
            factor = ((step + 1) / warmup if step < warmup else
                      (total_steps - step) / max(1, total_steps - warmup))
            for group in optimizer.param_groups:
                group['lr'] = config.learning_rate * factor
            optimizer.zero_grad(set_to_none=True)
            enc = classifier.encode([p.question for p in chunk], [p.paragraph for p in chunk])
            labels = torch.tensor([p.label for p in chunk], dtype=torch.float32, device=classifier.device)
            logits = classifier.model(**enc).logits.reshape(-1).float()
            weights = torch.tensor([sample_weights[i] for i in batch_indices],
                                   dtype=torch.float32, device=classifier.device)
            # All weights=1 gives exactly the ordinary mean BCE objective.
            loss = (loss_fn(logits, labels) * weights).mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss; stop and inspect the inputs')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(classifier.model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(chunk)
            batches.set_postfix(loss=f'{loss.item():.4f}')
            step += 1
        metrics = evaluate(classifier, dev, config.batch_size, config.selection_k)
        record = {'epoch': epoch + 1, 'train_loss': total_loss / len(train), 'dev': metrics}
        history.append(record)
        key = (metrics['all_gold_at_k'], -metrics['loss'])  # best = highest dev all-gold@k, then lowest dev loss
        if best_key is None or key > best_key:
            best_key = key
            classifier.save(output_dir / 'best')
            (output_dir / 'best_epoch.json').write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)
        (output_dir / 'training_report.json').write_text(json.dumps({
            'config': asdict(config), 'max_length': classifier.max_length,
            'positive_weight': positive_weight, 'train_pairs': len(train), 'dev_pairs': len(dev),
            'weighted_pairs': sum(w != 1 for w in sample_weights),
            'max_sample_weight': max(sample_weights), 'history': history}, indent=2))
    return history

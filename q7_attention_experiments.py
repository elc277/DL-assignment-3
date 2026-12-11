"""Shared reproducible training harness for Q7, Q8 and Q9."""
import argparse
import csv
import json
import random
from pathlib import Path

import torch
from torch import nn


def load_dataset(name):
    from data_trf import load_imdb, load_imdb_synth, load_xor
    return {"imdb": lambda: load_imdb(final=False),
            "imdb_synth": load_imdb_synth, "xor": load_xor}[name]()


def make_batch(sequences, labels, indices, pad_idx, max_length):
    selected = [torch.as_tensor(sequences[i][:max_length], dtype=torch.long)
                for i in indices]
    if any(len(s) == 0 for s in selected):
        raise ValueError("Empty sequences cannot be used with select pooling")
    x = nn.utils.rnn.pad_sequence(selected, batch_first=True, padding_value=pad_idx)
    y = torch.tensor([int(labels[i]) for i in indices], dtype=torch.long)
    return x, y


def batch_indices(sequences, batch_size, shuffle, rng, max_length):
    # Length bucketing limits quadratic attention cost; shuffle batch order.
    order = sorted(range(len(sequences)), key=lambda i: min(len(sequences[i]), max_length))
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        rng.shuffle(batches)
    return batches


def build_model(name, vocab_size, pad_idx, num_classes, args):
    common = dict(vocab_size=vocab_size, pad_idx=pad_idx,
                  emb_dim=args.emb_dim, num_classes=num_classes)
    if name == "simple":
        from q4_attention_model import AttentionClassifier
        return AttentionClassifier(**common, pool="select")
    if name == "full":
        from q6_multihead_attention import FullAttentionClassifier
        return FullAttentionClassifier(**common, heads=args.heads, pool="select")
    if name in {"position", "no_position"}:
        from q8_position_embeddings import PositionAttentionClassifier
        return PositionAttentionClassifier(**common, max_length=args.max_length,
                                           use_positions=name == "position")
    if name == "transformer":
        from q9_transformer_model import TransformerClassifier
        return TransformerClassifier(**common, heads=args.heads,
                                     max_length=args.max_length, dropout=args.dropout)
    raise ValueError(name)


@torch.inference_mode()
def evaluate(model, sequences, labels, pad_idx, args, device):
    model.eval()
    total_loss, correct = 0.0, 0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    for indices in batch_indices(sequences, args.batch_size, False, None, args.max_length):
        x, y = make_batch(sequences, labels, indices, pad_idx, args.max_length)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += loss_fn(logits, y).item()
        correct += (logits.argmax(dim=1) == y).sum().item()
    return total_loss / len(sequences), correct / len(sequences)


def run_experiment(dataset_name, model_name, args, device):
    (train_x, train_y), (val_x, val_y), (i2w, w2i), num_classes = load_dataset(dataset_name)
    # Reset seeds after dataset loaders (which reset Python's global random state).
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)
    pad_idx = w2i[".pad"]
    model = build_model(model_name, len(i2w), pad_idx, num_classes, args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    tag = (f"{model_name}_{dataset_name}_seed{args.seed}_e{args.epochs}"
           f"_b{args.batch_size}_lr{args.lr}_d{args.emb_dim}_h{args.heads}"
           f"_len{args.max_length}_drop{args.dropout}")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    run_dir = output / tag
    run_dir.mkdir(exist_ok=True)
    config = vars(args).copy()
    config.update(dataset=dataset_name, model=model_name, device=str(device),
                  train_size=len(train_x), val_size=len(val_x),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    best_accuracy, best_epoch = -1.0, 0
    print(f"\n{tag} ({device})", flush=True)
    with (run_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss", "val_accuracy"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss, count = 0.0, 0
            for indices in batch_indices(train_x, args.batch_size, True, rng, args.max_length):
                x, y = make_batch(train_x, train_y, indices, pad_idx, args.max_length)
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                loss.backward()
                if args.clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                optimizer.step()
                total_loss += loss.item() * len(y)
                count += len(y)
            val_loss, val_accuracy = evaluate(model, val_x, val_y, pad_idx, args, device)
            row = dict(epoch=epoch, train_loss=total_loss / count,
                       val_loss=val_loss, val_accuracy=val_accuracy)
            writer.writerow(row)
            handle.flush()
            print(f"epoch {epoch:02d}: train loss={row['train_loss']:.4f}, "
                  f"val loss={val_loss:.4f}, val accuracy={val_accuracy:.2%}", flush=True)
            if val_accuracy > best_accuracy:
                best_accuracy, best_epoch = val_accuracy, epoch
                if args.save_model:
                    torch.save(model.state_dict(), run_dir / "best.pt")
    summary = dict(**config, best_accuracy=best_accuracy, best_epoch=best_epoch,
                   final_accuracy=val_accuracy)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def parse_args(default_model="full", default_dataset="all"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["all", "imdb", "imdb_synth", "xor"], default=default_dataset)
    parser.add_argument("--model", choices=["simple", "full", "compare", "position", "no_position", "position_compare", "transformer"], default=default_model)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--emb-dim", type=int, default=300)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--clip", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", default="results_q6_q9")
    parser.add_argument("--save-model", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_length, args.emb_dim, args.heads, args.threads) < 1:
        parser.error("Positive dimensions, epochs and batch size are required")
    if args.lr <= 0 or not 0 <= args.dropout < 1 or args.clip < 0:
        parser.error("Invalid learning rate, dropout or clipping threshold")
    return args


def main(default_model="full", default_dataset="all"):
    args = parse_args(default_model, default_dataset)
    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; install the CUDA-enabled PyTorch build")
    datasets = ["imdb", "imdb_synth", "xor"] if args.dataset == "all" else [args.dataset]
    models = {"compare": ["simple", "full"],
              "position_compare": ["no_position", "position"]}.get(args.model, [args.model])
    for dataset_name in datasets:
        for model_name in models:
            run_experiment(dataset_name, model_name, args, device)


if __name__ == "__main__":
    main(default_model="compare")

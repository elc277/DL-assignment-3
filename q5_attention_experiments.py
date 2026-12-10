import argparse
import random

import torch
from torch import nn

from data_trf import load_imdb, load_imdb_synth, load_xor
from q4_attention_model import AttentionClassifier


LOADERS = {
    "imdb": lambda: load_imdb(final=False),
    "imdb_synth": load_imdb_synth,
    "xor": load_xor,
}


def make_batch(sequences, labels, indices, pad_idx, max_length):
    selected_sequences = [
        list(sequences[int(i)])[:max_length] for i in indices
    ]
    selected_labels = [int(labels[int(i)]) for i in indices]

    length = max(len(sequence) for sequence in selected_sequences)
    x = torch.full(
        (len(selected_sequences), length), pad_idx, dtype=torch.long
    )

    for row, sequence in enumerate(selected_sequences):
        if sequence:
            x[row, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)

    y = torch.tensor(selected_labels, dtype=torch.long)
    return x, y


def evaluate(model, sequences, labels, pad_idx, batch_size, max_length, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    count = len(sequences)
    loss_fn = nn.CrossEntropyLoss(reduction="sum")

    with torch.inference_mode():
        for start in range(0, count, batch_size):
            indices = range(start, min(start + batch_size, count))
            x, y = make_batch(
                sequences, labels, indices, pad_idx, max_length
            )
            x, y = x.to(device), y.to(device)

            logits = model(x)
            total_loss += loss_fn(logits, y).item()
            correct += (logits.argmax(dim=1) == y).sum().item()

    return total_loss / count, correct / count


def train_one_dataset(name, args, device):
    (train_x, train_y), (val_x, val_y), (i2w, w2i), num_classes = LOADERS[name]()
    pad_idx = w2i[".pad"]

    model = AttentionClassifier(
        vocab_size=len(i2w),
        pad_idx=pad_idx,
        emb_dim=300,
        num_classes=num_classes,
        pool="select",
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    print(f"\nDataset={name}, pool=select, epochs={args.epochs}, "
          f"batch_size={args.batch_size}, lr={args.lr}, "
          f"max_length={args.max_length}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(0, len(train_x), args.batch_size))
        random.shuffle(order)

        total_loss = 0.0
        total_examples = 0

        for start in order:
            indices = range(start, min(start + args.batch_size, len(train_x)))
            x, y = make_batch(
                train_x, train_y, indices, pad_idx, args.max_length
            )
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

            batch_count = len(y)
            total_loss += loss.item() * batch_count
            total_examples += batch_count

        val_loss, val_accuracy = evaluate(
            model, val_x, val_y, pad_idx,
            args.batch_size, args.max_length, device
        )
        train_loss = total_loss / total_examples
        print(
            f"epoch {epoch:02d}: training loss={train_loss:.4f}, "
            f"validation loss={val_loss:.4f}, "
            f"validation accuracy={val_accuracy:.2%}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["all", "imdb", "imdb_synth", "xor"],
        default="all",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    datasets = ["imdb", "imdb_synth", "xor"] if args.dataset == "all" else [args.dataset]
    for name in datasets:
        train_one_dataset(name, args, device)


if __name__ == "__main__":
    main()
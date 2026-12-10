import argparse
import random

import torch
from torch import nn

from data_trf import load_imdb, load_imdb_synth, load_xor
from q1_padding import make_batch
from q2_baseline_model import BaselineClassifier


def load_dataset(name):
    if name == "imdb":
        return load_imdb(final=False)
    if name == "imdb_synth":
        return load_imdb_synth()
    if name == "xor":
        return load_xor()
    raise ValueError(f"Unknown dataset: {name}")


def batch_starts(n, batch_size, shuffle):
    starts = list(range(0, n, batch_size))
    if shuffle:
        random.shuffle(starts)
    return starts


def evaluate(model, sequences, labels, pad_idx, batch_size, max_length, device):
    model.eval()
    correct = 0

    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            size = min(batch_size, len(sequences) - start)
            x, y = make_batch(
                sequences, labels, start, size, pad_idx, max_length
            )
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(dim=1) == y).sum().item()

    return correct / len(sequences)


def run_experiment(
    dataset_name, pool, epochs, batch_size, learning_rate, max_length, device
):
    (x_train, y_train), (x_val, y_val), (i2w, w2i), num_classes = (
        load_dataset(dataset_name)
    )
    pad_idx = w2i[".pad"]

    model = BaselineClassifier(
        vocab_size=len(i2w),
        pad_idx=pad_idx,
        emb_dim=300,
        num_classes=num_classes,
        pool=pool,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    print(
        f"\nDataset={dataset_name}, pool={pool}, epochs={epochs}, "
        f"batch_size={batch_size}, lr={learning_rate}"
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_examples = 0

        for start in batch_starts(len(x_train), batch_size, shuffle=True):
            size = min(batch_size, len(x_train) - start)
            x, y = make_batch(
                x_train, y_train, start, size, pad_idx, max_length
            )
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * size
            total_examples += size

        val_accuracy = evaluate(
            model, x_val, y_val, pad_idx, batch_size, max_length, device
        )
        mean_loss = total_loss / total_examples
        print(
            f"epoch {epoch + 1}: "
            f"training loss={mean_loss:.4f}, "
            f"validation accuracy={val_accuracy:.4%}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["imdb", "imdb_synth", "xor", "all"],
        default="all",
    )
    parser.add_argument(
        "--pool", choices=["mean", "max", "select"], default="mean"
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
    print("Using device:", device)

    datasets = (
        ["imdb", "imdb_synth", "xor"]
        if args.dataset == "all"
        else [args.dataset]
    )

    for dataset_name in datasets:
        run_experiment(
            dataset_name,
            args.pool,
            args.epochs,
            args.batch_size,
            args.lr,
            args.max_length,
            device,
        )


if __name__ == "__main__":
    main()
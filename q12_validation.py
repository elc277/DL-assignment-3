"""Train the Q11 language model and measure held-out bits per character."""

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from data_trf import load_toy
from q10_sequence_batch import make_next_token_batch
from q11_autoregressive_model import AutoregressiveTransformer


@torch.inference_mode()
def validation_bits(model, data, context, batch_size, batches=1000, seed=1):
    """Estimate mean negative log2 probability with full context per target."""
    model.eval()
    rng = torch.Generator(device=data.device).manual_seed(seed)
    offsets = torch.arange(context + 1, device=data.device)
    total_nll = 0.0
    for _ in range(batches):
        starts = torch.randint(
            data.numel() - context, (batch_size,), device=data.device, generator=rng
        )
        windows = data[starts[:, None] + offsets].long()
        logits = model(windows[:, :-1])[:, -1, :]
        total_nll += F.cross_entropy(logits, windows[:, -1], reduction="sum").item()
    return total_nll / (batches * batch_size * math.log(2))


def make_parser(description, output, steps, eval_every):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--steps", type=int, default=steps)
    parser.add_argument("--eval-every", type=int, default=eval_every)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--val-batches", type=int, default=1000)
    parser.add_argument("--val-batch-size", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--emb-dim", type=int, default=96)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, default=Path(output))
    return parser


def parse_args(parser):
    args = parser.parse_args()
    positive = (
        args.steps, args.eval_every, args.log_every, args.val_batches,
        args.val_batch_size, args.batch_size, args.context, args.emb_dim,
        args.heads, args.layers, args.threads,
    )
    if min(positive) < 1 or args.emb_dim % args.heads:
        parser.error("Use positive sizes and an embedding dimension divisible by the heads.")
    if args.lr <= 0 or args.clip <= 0 or args.warmup < 0 or not 0 <= args.dropout < 1:
        parser.error("Invalid learning rate, gradient clipping, warmup, or dropout.")
    if hasattr(args, "temperature"):
        if args.context < 16 or args.sample_chars < 1 or args.temperature < 0:
            parser.error("Generation requires context >= 16, sample chars >= 1, and temperature >= 0.")
    return args


def plot_metrics(train_rows, val_rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True, layout="constrained")
    steps = [row["step"] for row in train_rows]
    axes[0].plot(steps, [row["train_bits_per_token"] for row in train_rows])
    axes[0].set_ylabel("Training loss\n(bits/token)")
    axes[1].plot(
        [row["step"] for row in val_rows],
        [row["val_bits_per_character"] for row in val_rows],
        marker="o",
    )
    axes[1].set_ylabel("Validation loss\n(bits/character)")
    axes[2].plot(steps, [row["grad_norm_before_clip"] for row in train_rows])
    axes[2].set_ylabel("Mean gradient norm\nbefore clipping")
    axes[2].set_xlabel("Training batches")
    fig.savefig(output / "curves.png", dpi=180)
    plt.close(fig)


def run_training(args, on_evaluation=None, on_finish=None):
    """Train on all positions and evaluate held-out last positions."""
    torch.set_num_threads(args.threads)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu or a CUDA-enabled PyTorch setup.")
    device = torch.device(device_name)

    (train, val), (vocab, _) = load_toy(final=False)
    if args.context >= min(train.numel(), val.numel()):
        raise ValueError("Both splits need at least context + 1 characters.")
    train, val = train.to(device), val.to(device)
    torch.manual_seed(args.seed)
    model = AutoregressiveTransformer(
        len(vocab), emb_dim=args.emb_dim, heads=args.heads, max_length=args.context,
        dropout=args.dropout, layers=args.layers,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update(output=str(output), device=str(device), train_chars=train.numel(),
                  val_chars=val.numel(), vocab_size=len(vocab))
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    train_rows, val_rows = [], []
    best_bits, best_step = math.inf, 0
    with (output / "training.csv").open("w", newline="") as train_file, (
        output / "validation.csv"
    ).open("w", newline="") as val_file:
        train_writer = csv.DictWriter(train_file, fieldnames=[
            "step", "train_bits_per_token", "grad_norm_before_clip", "lr",
        ])
        val_writer = csv.DictWriter(val_file, fieldnames=[
            "step", "val_bits_per_character", "val_samples",
        ])
        train_writer.writeheader()
        val_writer.writeheader()

        def evaluate(step):
            nonlocal best_bits, best_step
            bits = validation_bits(
                model, val, args.context, args.val_batch_size, args.val_batches,
            )
            row = {
                "step": step,
                "val_bits_per_character": bits,
                "val_samples": args.val_batches * args.val_batch_size,
            }
            val_rows.append(row)
            val_writer.writerow(row)
            val_file.flush()
            print(f"Step {step:>6}: validation {bits:.4f} bits/character", flush=True)
            if bits < best_bits:
                best_bits, best_step = bits, step
                torch.save(
                    {"step": step, "model": model.state_dict(), "vocab": vocab, "config": config},
                    output / "best.pt",
                )
            if on_evaluation is not None:
                on_evaluation(model, val, vocab, step, args)

        evaluate(0)
        model.train()
        window_loss, window_tokens, window_norm, window_steps = 0.0, 0, 0.0, 0
        for step in range(1, args.steps + 1):
            lr = args.lr * min(1.0, step / max(1, args.warmup))
            optimizer.param_groups[0]["lr"] = lr
            inputs, targets = make_next_token_batch(train, args.batch_size, args.context)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            token_count = targets.numel()
            loss_sum = F.cross_entropy(logits.transpose(1, 2), targets, reduction="sum")
            (loss_sum / token_count).backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.clip, error_if_nonfinite=True,
            )
            optimizer.step()

            window_loss += loss_sum.item()
            window_tokens += token_count
            window_norm += norm.item()
            window_steps += 1
            if step % args.log_every == 0 or step == args.steps:
                row = {
                    "step": step,
                    "train_bits_per_token": window_loss / (window_tokens * math.log(2)),
                    "grad_norm_before_clip": window_norm / window_steps,
                    "lr": lr,
                }
                train_rows.append(row)
                train_writer.writerow(row)
                train_file.flush()
                window_loss, window_tokens, window_norm, window_steps = 0.0, 0, 0.0, 0

            if step % args.eval_every == 0 or step == args.steps:
                evaluate(step)
                model.train()

    summary = {
        "initial_bits_per_character": val_rows[0]["val_bits_per_character"],
        "final_bits_per_character": val_rows[-1]["val_bits_per_character"],
        "best_bits_per_character": best_bits,
        "best_step": best_step,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_metrics(train_rows, val_rows, output)
    if on_finish is not None:
        best = torch.load(output / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(best["model"])
        on_finish(model, val, vocab, best_step, args)
    return summary


if __name__ == "__main__":
    parser = make_parser(__doc__, "results_q12", steps=2000, eval_every=2000)
    run_training(parse_args(parser))

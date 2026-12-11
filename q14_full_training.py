"""Run a longer toy-language experiment and sample the best checkpoint."""

import json

from q12_validation import make_parser, parse_args, run_training
from q13_sampling import add_sampling_args, log_sample, sample_record


def save_best_samples(model, val, vocab, step, args):
    # Compare the selected sampling temperature with a cooler distribution.
    temperatures = sorted({args.temperature, 0.7})
    samples = [sample_record(model, val, vocab, step, args, t) for t in temperatures]
    (args.output / "best_samples.json").write_text(
        json.dumps(samples, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = make_parser(__doc__, "results_q14", steps=100_000, eval_every=10_000)
    run_training(
        parse_args(add_sampling_args(parser)),
        on_evaluation=log_sample,
        on_finish=save_best_samples,
    )

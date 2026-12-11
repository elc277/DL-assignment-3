"""Train for 50,000 batches and sample at each validation checkpoint."""

import json

import torch

from q12_validation import make_parser, parse_args, run_training


PROMPT_LENGTH = 16


def add_sampling_args(parser):
    parser.add_argument("--sample-chars", type=int, default=240)
    parser.add_argument("--temperature", type=float, default=1.0)
    return parser


def decode(token_ids, vocab):
    """Display the loader's special tokens visibly if the model samples them."""
    return "".join(vocab[i] if len(vocab[i]) == 1 else f"[{vocab[i]}]" for i in token_ids)


def validation_prompt(data, continuation_length):
    # The same random validation prompt and reference are used at every checkpoint.
    rng = torch.Generator(device="cpu").manual_seed(2)
    span = min(data.numel(), PROMPT_LENGTH + continuation_length)
    start = torch.randint(data.numel() - span + 1, (), generator=rng).item()
    return data[start:start + PROMPT_LENGTH].long(), data[start + PROMPT_LENGTH:start + span]


@torch.inference_mode()
def generate(model, prompt, new_tokens, temperature, seed=3):
    """Generate one character at a time using up to the last L input tokens."""
    model.eval()
    rng = torch.Generator(device=prompt.device).manual_seed(seed)
    tokens = prompt
    for _ in range(new_tokens):
        context = tokens[-model.max_length:].unsqueeze(0)
        logits = model(context)[0, -1]
        if temperature == 0:
            next_token = logits.argmax().reshape(1)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1, generator=rng)
        tokens = torch.cat((tokens, next_token))
    return tokens[prompt.numel():]


def sample_record(model, val, vocab, step, args, temperature):
    prompt, reference = validation_prompt(val, args.sample_chars)
    continuation = generate(model, prompt, args.sample_chars, temperature)
    return {
        "step": step,
        "temperature": temperature,
        "prompt": decode(prompt.tolist(), vocab),
        "continuation": decode(continuation.tolist(), vocab),
        "reference_continuation": decode(reference.tolist(), vocab),
    }


def log_sample(model, val, vocab, step, args):
    record = sample_record(model, val, vocab, step, args, args.temperature)
    with (args.output / "samples.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Sample at step {step}: {record['prompt'] + record['continuation']}", flush=True)


if __name__ == "__main__":
    parser = make_parser(__doc__, "results_q13", steps=50_000, eval_every=10_000)
    run_training(parse_args(add_sampling_args(parser)), on_evaluation=log_sample)

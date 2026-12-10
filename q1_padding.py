import torch


def make_batch(sequences, labels, start, batch_size, pad_idx, max_length=None):
    batch_sequences = sequences[start:start + batch_size]
    batch_labels = labels[start:start + batch_size]

    if not batch_sequences:
        raise ValueError("The selected batch is empty.")

    longest = max(len(sequence) for sequence in batch_sequences)
    sequence_length = longest if max_length is None else min(longest, max_length)

    padded_sequences = []
    for sequence in batch_sequences:
        sequence = sequence[:sequence_length]
        padding = [pad_idx] * (sequence_length - len(sequence))
        padded_sequences.append(sequence + padding)

    x = torch.tensor(padded_sequences, dtype=torch.long)
    y = torch.tensor(batch_labels, dtype=torch.long)
    return x, y



#Test
if __name__ == "__main__":
    sequences = [[4, 7, 9], [6], [8, 2]]
    labels = [1, 0, 1]

    x, y = make_batch(sequences, labels, 0, 3, pad_idx=0)

    print(x)
    print(y)
    print(x.shape, x.dtype)
    print(y.shape, y.dtype)

    assert x.tolist() == [[4, 7, 9], [6, 0, 0], [8, 2, 0]]
    assert y.tolist() == [1, 0, 1]
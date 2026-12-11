import unittest
import torch
from torch.nn import functional as F

from q10_sequence_batch import sample_batch, make_next_token_batch
from q11_autoregressive_model import AutoregressiveTransformer


class TestAutoregressive(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.data = torch.arange(20, dtype=torch.uint8)
        self.model = AutoregressiveTransformer(20, emb_dim=24, heads=6,
                                                max_length=16, dropout=0.1)

    def test_batch_shape_dtype_and_contiguity(self):
        x = sample_batch(self.data, 8, 5)
        self.assertEqual(x.shape, (8, 5))
        self.assertEqual(x.dtype, torch.long)
        self.assertTrue(torch.all(x[:, 1:] - x[:, :-1] == 1))

    def test_full_sequence_and_length_one(self):
        x = sample_batch(self.data, 2, 20)
        torch.testing.assert_close(x, self.data.long().repeat(2, 1))
        self.assertEqual(sample_batch(self.data, 2, 1).shape, (2, 1))

    def test_invalid_length(self):
        with self.assertRaises(ValueError):
            sample_batch(self.data, 2, 21)

    def test_shifted_targets(self):
        x, y = make_next_token_batch(self.data, 4, 6)
        self.assertEqual(x.shape, (4, 6))
        self.assertEqual(y.shape, (4, 6))
        torch.testing.assert_close(y[:, :-1], x[:, 1:])
        self.assertTrue(torch.all(y - x == 1))

    def test_logits_shape(self):
        x, _ = make_next_token_batch(self.data, 4, 6)
        self.assertEqual(self.model(x).shape, (4, 6, 20))

    def test_no_future_information(self):
        self.model.eval()
        a = torch.tensor([[1, 2, 3, 4, 5, 6]])
        b = torch.tensor([[1, 2, 3, 9, 8, 7]])
        with torch.no_grad():
            ya, yb = self.model(a), self.model(b)
            prefix = self.model(a[:, :3])
        torch.testing.assert_close(ya[:, :3], yb[:, :3], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(ya[:, :3], prefix, atol=1e-6, rtol=1e-5)

    def test_backward(self):
        x, y = make_next_token_batch(self.data, 4, 6)
        logits = self.model(x)
        loss = F.cross_entropy(logits.transpose(1, 2), y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in self.model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)

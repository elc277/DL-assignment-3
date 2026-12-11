import unittest
import torch
from q6_multihead_attention import MultiHeadAttention, FullAttentionClassifier
from q8_position_embeddings import PositionAttentionClassifier
from q9_transformer_model import TransformerBlock, TransformerClassifier
from q7_attention_experiments import make_batch

class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(2, 4, 24)
        self.tokens = torch.tensor([[2, 3, 5, 0], [4, 3, 0, 0]])
        self.mask = self.tokens != 0

    def test_attention_shape_and_gradients(self):
        model = MultiHeadAttention(24, 6)
        out = model(self.x, self.mask)
        self.assertEqual(out.shape, self.x.shape)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue((out[~self.mask] == 0).all())
        out.square().mean().backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_matches_torch_reference(self):
        custom = MultiHeadAttention(24, 6).eval()
        ref = torch.nn.MultiheadAttention(24, 6, batch_first=True).eval()
        with torch.no_grad():
            ref.in_proj_weight.copy_(torch.cat([custom.toqueries.weight, custom.tokeys.weight, custom.tovalues.weight]))
            ref.in_proj_bias.copy_(torch.cat([custom.toqueries.bias, custom.tokeys.bias, custom.tovalues.bias]))
            ref.out_proj.load_state_dict(custom.unifyheads.state_dict())
            expected, _ = ref(self.x, self.x, self.x, key_padding_mask=~self.mask)
            actual = custom(self.x, self.mask)
        torch.testing.assert_close(actual[self.mask], expected[self.mask])

    def test_causal_attention(self):
        model = MultiHeadAttention(24, 6).eval()
        changed = self.x.clone()
        changed[:, 2:] += 10
        with torch.no_grad():
            a = model(self.x, causal=True)
            b = model(changed, causal=True)
        torch.testing.assert_close(a[:, :2], b[:, :2])

    def test_all_padding(self):
        model = MultiHeadAttention(24, 6)
        self.assertTrue(torch.isfinite(model(self.x, torch.zeros_like(self.mask))).all())

    def test_classifiers_and_padding(self):
        for model in [FullAttentionClassifier(10, 0, 24, heads=6),
                      PositionAttentionClassifier(10, 0, 24),
                      PositionAttentionClassifier(10, 0, 24, use_positions=False),
                      TransformerClassifier(10, 0, 24, heads=6)]:
            model.eval()
            out = model(self.tokens)
            self.assertEqual(out.shape, (2, 2))
            self.assertTrue(torch.isfinite(out).all())
            extra_pad = torch.nn.functional.pad(self.tokens, (0, 2))
            torch.testing.assert_close(out, model(extra_pad), atol=1e-6, rtol=1e-5)
            out.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))

    def test_position_ablation_and_block(self):
        torch.manual_seed(0)
        a = PositionAttentionClassifier(10, 0, 24, use_positions=False)
        torch.manual_seed(0)
        b = PositionAttentionClassifier(10, 0, 24, use_positions=True)
        for name, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[name])
        block = TransformerBlock(24, 6)
        self.assertEqual(block.feedforward[0].out_features, 96)
        self.assertEqual(block(self.x, self.mask).shape, self.x.shape)
        self.assertEqual(len(TransformerClassifier(10, 0, 24, heads=6).blocks), 3)

    def test_batch(self):
        x, y = make_batch([[1, 2, 3], [4]], [0, 1], [1, 0], 0, 2)
        torch.testing.assert_close(x, torch.tensor([[4, 0], [1, 2]]))
        torch.testing.assert_close(y, torch.tensor([1, 0]))

if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)

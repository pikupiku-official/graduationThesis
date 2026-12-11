"""Compare completion-only computation with HF's full masked causal loss."""

import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cmhg_qlora_runtime import completion_loss, completion_positions


class CompletionTests(unittest.TestCase):
    def test_positions_include_first_target_and_eos(self):
        positions, target = completion_positions(torch.tensor([[-100, -100, 7, 8, 9]]))
        self.assertEqual(positions.tolist(), [1, 2, 3])
        self.assertEqual(target.tolist(), [7, 8, 9])

    def test_invalid_or_empty_supervision_fails(self):
        for labels in [torch.tensor([[1, 2]]), torch.tensor([[-100, -100]]), torch.tensor([[-100]])]:
            with self.assertRaises(ValueError):
                completion_positions(labels)

    def test_full_masked_loss_and_every_parameter_gradient_agree(self):
        torch.manual_seed(42)
        config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, attention_dropout=0.0, use_cache=False)
        model = Qwen3ForCausalLM(config).float().eval()
        tokens = torch.randint(0, 64, (1, 13))
        labels = tokens.clone()
        labels[:, :7] = -100
        # Also check a masked gap and ignored right padding, not only a suffix.
        labels[:, 9] = -100
        labels[:, -1] = -100
        mask = torch.ones_like(tokens)
        mask[:, -1] = 0
        full = model(input_ids=tokens, attention_mask=mask, labels=labels).loss
        full.backward()
        expected = {n: p.grad.clone() for n, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        compact = completion_loss(model, tokens, labels, mask)
        compact.backward()
        torch.testing.assert_close(compact, full, rtol=1e-6, atol=1e-6)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad, expected[name], rtol=1e-5, atol=1e-6, msg=name)


if __name__ == "__main__":
    unittest.main()

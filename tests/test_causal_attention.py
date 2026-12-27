import unittest
from types import SimpleNamespace

import torch

from mingpt.model import CausalSelfAttention


class TestCausalAttention(unittest.TestCase):
    def test_future_tokens_do_not_change_prefix(self):
        config = SimpleNamespace(n_embd=8, n_head=2, block_size=6,
                                 attn_pdrop=0.0, resid_pdrop=0.0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            attention = CausalSelfAttention(config).eval()
            x = torch.randn(2, 6, config.n_embd)

        # Compare the same prefix alone, with a suffix, and with a different suffix.
        with torch.no_grad():
            prefix = attention(x[:, :3])
            self.assertTrue(torch.allclose(attention(x)[:, :3], prefix, atol=1e-6))
            x[:, 3:] *= -1
            self.assertTrue(torch.allclose(attention(x)[:, :3], prefix, atol=1e-6))

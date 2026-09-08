import io
import sys
import unittest
from unittest.mock import patch

import torch

from models.build_model import build_model
from models.linearsumm import LinearSumm
from utils.config import get_config


class ConfigTests(unittest.TestCase):
    def test_defaults_and_overrides(self):
        for dataset in ('mosu', 'mrhisum'):
            with patch.object(sys, 'argv', ['main.py', '--dataset', dataset]):
                cfg = get_config()
            self.assertEqual(cfg.model, 'linearsumm')
            self.assertEqual(cfg.num_flat_layers, 3)
            self.assertEqual(cfg.modality_dropout_prob, 0.0)
        with patch.object(sys, 'argv', ['main.py', '--num_flat_layers', '2']):
            self.assertEqual(get_config().num_flat_layers, 2)


@unittest.skipUnless(torch.cuda.is_available(), 'Real Mamba requires CUDA')
class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = LinearSumm(8, 8, 8, 16, 24, 4, 0.0).cuda()
        self.inputs = [torch.randn(2, 9, 8, device='cuda') for _ in range(3)]
        self.mask = torch.arange(9, device='cuda')[None] < torch.tensor([5, 9], device='cuda')[:, None]

    def test_full_resolution_backward_and_roundtrip(self):
        output, weights = self.model(*self.inputs, mask=self.mask)
        self.assertEqual(output.shape, (2, 9))
        self.assertEqual(set(weights), set('vta'))
        loss = (output[self.mask] - 0.2).square().mean()
        loss.backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        buf = io.BytesIO()
        torch.save(self.model.state_dict(), buf)
        buf.seek(0)
        self.model.load_state_dict(torch.load(buf, weights_only=True))
        torch.testing.assert_close(output, self.model(*self.inputs, mask=self.mask)[0])

    def test_padding_does_not_change_valid_predictions(self):
        self.model.eval()
        with torch.no_grad():
            batch = self.model(*self.inputs, mask=self.mask)[0]
            single = self.model(*[x[:1, :5] for x in self.inputs])[0]
            torch.testing.assert_close(batch[:1, :5], single, atol=2e-5, rtol=2e-5)
            changed = [x.masked_fill(~self.mask[..., None], 1e4) for x in self.inputs]
            perturbed = self.model(*changed, mask=self.mask)[0]
            torch.testing.assert_close(batch[self.mask], perturbed[self.mask])
            for length in (1, 7, 16):
                scores, _ = self.model(*[x[:1, :1].expand(-1, length, -1) for x in self.inputs])
                self.assertEqual(scores.shape, (1, length))

    def test_configured_models(self):
        for dataset in ('mosu', 'mrhisum'):
            with patch.object(sys, 'argv', ['main.py', '--dataset', dataset]):
                cfg = get_config()
            model = build_model(cfg).cuda().eval()
            inputs = [torch.randn(1, 5, dim, device='cuda') for dim in (cfg.visual_dim, cfg.text_dim, cfg.audio_dim)]
            with torch.no_grad():
                self.assertEqual(model(*inputs)[0].shape, (1, 5))
            self.assertEqual(len(model.flat_stack.layers), 3)
            self.assertFalse(hasattr(model, 'encoder_blocks'))


if __name__ == '__main__':
    unittest.main()

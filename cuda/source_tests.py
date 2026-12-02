"""Synthetic CPU checks for the x8 source review.

Run from the prepared source root. No data bundle, network or CUDA is used.
These checks require NumPy, PyTorch and safetensors; nothing is silently skipped.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import cifg_data as data
from cifg_torch import CIFGLM, MLXAdamW, loss_fn
from train_cuda import lr_at, main, require_private_destination, sha, verify_package


class RunnerGuardChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.package = self.root / 'package'
        (self.package / 'data').mkdir(parents=True)
        self.config = dict(max_steps=102195, batch_size=256, max_len=64, params=2025114,
                           oversample=dict(nus=8, taskmaster=8, oasst2=8, taskmaster3=1))
        self.write_package()
        self.out = self.root / 'outputs' / 'run'
        self.api = Mock()
        self.api.repo_info.return_value = SimpleNamespace(private=True)

    def write_package(self):
        path = self.package / 'data' / 'config.json'
        path.write_text(json.dumps(self.config))
        self.manifest = dict(schema='localtype-cuda-input-v1', private=True,
                             files={'data/config.json': dict(bytes=path.stat().st_size, sha256=sha(path))})
        self.write_manifest()

    def write_manifest(self):
        (self.package / 'manifest.json').write_text(json.dumps(self.manifest))

    def run_main(self):
        args = ['train_cuda.py', '--package', str(self.package), '--out', str(self.out),
                '--mode', 'smoke', '--repo', 'example/private', '--prefix', 'new-run']
        hub = SimpleNamespace(HfApi=Mock(return_value=self.api))
        with patch.object(sys, 'argv', args), patch.dict(sys.modules, huggingface_hub=hub):
            main()

    def test_valid_package(self):
        self.assertEqual(verify_package(self.package), sha(self.package / 'manifest.json'))

    def test_manifest_schema_and_privacy(self):
        for key, value in [('schema', 'unknown'), ('private', False), ('private', 'true')]:
            with self.subTest(key=key, value=value):
                self.write_package()
                self.manifest[key] = value
                self.write_manifest()
                with self.assertRaises(ValueError):
                    verify_package(self.package)

    def test_file_size_and_hash(self):
        path = self.package / 'data' / 'config.json'
        original = path.read_bytes()
        for content in [original + b' ', b'X' * len(original)]:
            with self.subTest(size=len(content)):
                path.write_bytes(content)
                with self.assertRaises(ValueError):
                    verify_package(self.package)

    def test_paths_cannot_escape_package(self):
        outside = self.root / 'outside'
        outside.write_text('synthetic')
        (self.package / 'link').symlink_to(outside)
        for name in ['../outside', str(outside), 'link']:
            with self.subTest(name=name):
                self.manifest['files'] = {name: dict(bytes=outside.stat().st_size, sha256=sha(outside))}
                self.write_manifest()
                with self.assertRaises(ValueError):
                    verify_package(self.package)

    def test_test_split_rejected(self):
        (self.package / 'data' / 'test.tokens.npy').write_bytes(b'')
        with self.assertRaises(ValueError):
            verify_package(self.package)

    def test_privacy_is_checked_each_time(self):
        require_private_destination(self.api, 'example/private')
        self.api.repo_info.return_value.private = False
        with self.assertRaises(ValueError):
            require_private_destination(self.api, 'example/private')
        self.assertEqual(self.api.repo_info.call_count, 2)
        self.api.upload_folder.assert_not_called()

    def test_existing_output_rejected(self):
        self.out.mkdir(parents=True)
        marker = self.out / 'keep.txt'
        marker.write_text('keep')
        with self.assertRaises(FileExistsError):
            self.run_main()
        self.assertEqual(marker.read_text(), 'keep')
        self.api.repo_info.assert_not_called()

    def test_dangling_output_symlink_rejected(self):
        self.out.parent.mkdir(parents=True)
        self.out.symlink_to(self.root / 'missing', target_is_directory=True)
        with self.assertRaises(FileExistsError):
            self.run_main()

    def test_invalid_package_creates_no_outputs(self):
        self.manifest['private'] = False
        self.write_manifest()
        with self.assertRaises(ValueError):
            self.run_main()
        self.assertFalse(self.out.parent.exists())
        self.api.repo_info.assert_not_called()

    def test_invalid_config_creates_no_outputs(self):
        for key, value in [('max_steps', 1), ('oversample', {})]:
            with self.subTest(key=key):
                original = self.config[key]
                self.config[key] = value
                self.write_package()
                with self.assertRaises(ValueError):
                    self.run_main()
                self.config[key] = original
                self.assertFalse(self.out.parent.exists())
                self.api.repo_info.assert_not_called()

    def test_public_destination_creates_no_outputs(self):
        self.api.repo_info.return_value.private = False
        with self.assertRaises(ValueError):
            self.run_main()
        self.assertFalse(self.out.parent.exists())
        self.api.upload_folder.assert_not_called()

    def test_privacy_lookup_failure_creates_no_outputs(self):
        self.api.repo_info.side_effect = RuntimeError('lookup failed')
        with self.assertRaises(RuntimeError):
            self.run_main()
        self.assertFalse(self.out.parent.exists())
        self.api.upload_folder.assert_not_called()

    def test_visibility_change_blocks_failure_upload(self):
        self.api.repo_info.side_effect = [SimpleNamespace(private=True), SimpleNamespace(private=False)]
        with patch('train_cuda.torch') as mocked_torch, patch('train_cuda.parity', side_effect=RuntimeError('stop')):
            mocked_torch.__version__ = 'synthetic'
            mocked_torch.version.cuda = 'synthetic'
            mocked_torch.cuda.get_device_name.return_value = 'synthetic'
            with self.assertRaisesRegex(ValueError, 'Output must remain private'):
                self.run_main()
        self.assertTrue(self.out.is_dir())
        self.assertEqual(self.api.repo_info.call_count, 2)
        self.api.upload_folder.assert_not_called()
        self.assertFalse((self.out / 'checksums.json').exists())


class SyntheticSourceChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(71)

    def test_cifg_state_and_padding_gradients(self):
        model = CIFGLM(11, 4, 7)
        x = torch.tensor([[1, 4, 5], [1, 6, 0]])
        y = torch.tensor([[4, 5, 2], [6, 2, 0]])
        mask = torch.tensor([[1., 1., 1.], [1., 1., 0.]])
        logits, state = model(x)
        first, partial = model(x[:, :1])
        last, continued = model(x[:, 1:], partial)
        torch.testing.assert_close(torch.cat([first, last], 1), logits)
        for a, b in zip(state, continued):
            torch.testing.assert_close(a, b)
        original = loss_fn(model, x, y, mask)
        original.backward()
        gradients = {k: p.grad.clone() for k, p in model.named_parameters()}
        model.zero_grad()
        padded = loss_fn(model, torch.nn.functional.pad(x, (0, 5)),
                         torch.nn.functional.pad(y, (0, 5)),
                         torch.nn.functional.pad(mask, (0, 5)))
        padded.backward()
        torch.testing.assert_close(original, padded)
        for k, p in model.named_parameters():
            torch.testing.assert_close(gradients[k], p.grad, atol=2e-7, rtol=2e-5)

    def test_uncorrected_adamw_against_numpy(self):
        model = CIFGLM(11, 4, 7)
        opt = MLXAdamW(model, weight_decay=.01, clip=.1)
        expected = {k: p.detach().numpy().copy() for k, p in model.named_parameters()}
        moments = {k: [np.zeros_like(v), np.zeros_like(v)] for k, v in expected.items()}
        for step in range(3):
            grads = {k: np.full_like(v, .2 + step * .1) for k, v in expected.items()}
            norm = np.sqrt(sum((g * g).sum() for g in grads.values()))
            scale = min(1., .1 / (norm + 1e-6))
            for k, p in model.named_parameters():
                p.grad = torch.from_numpy(grads[k].copy())
                g = grads[k] * scale
                m, v = moments[k]
                m[:] = .9 * m + .1 * g
                v[:] = .999 * v + .001 * g * g
                expected[k] = expected[k] * (1 - .002 * .01) - .002 * m / (np.sqrt(v) + 1e-8)
            opt.step(.002)
            for k, p in model.named_parameters():
                np.testing.assert_allclose(p.detach().numpy(), expected[k], atol=2e-7, rtol=2e-6)

    def test_synthetic_checkpoint_roundtrip(self):
        model = CIFGLM(11, 4, 7)
        opt = MLXAdamW(model)
        x = torch.tensor([[1, 4, 5]])
        y = torch.tensor([[4, 5, 2]])
        mask = torch.ones((1, 3))
        loss_fn(model, x, y, mask).backward()
        opt.step(.001)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            save_file(model.state_dict(), str(root / 'tiny.safetensors'))
            torch.save(opt.state_dict(), root / 'tiny.pt')
            restored = CIFGLM(11, 4, 7)
            restored.load_state_dict(load_file(str(root / 'tiny.safetensors')))
            other = MLXAdamW(restored)
            other.load_state_dict(torch.load(root / 'tiny.pt', weights_only=True))
        for current, optimizer in ((model, opt), (restored, other)):
            current.zero_grad()
            loss_fn(current, x, y, mask).backward()
            optimizer.step(.0005)
        for k, value in model.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[k], rtol=0, atol=0)

    def test_batch_contract_seeded_order_and_cursor(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'vocab.txt'
            path.write_text('<pad>\n<s>\n</s>\n<unk>\nhello\nthere\n')
            vocab = data.Vocab.load(str(path))
        x, y, mask = data.make_batch([np.array([4, 5]), np.array([4])], vocab, 64, round_to=64)
        self.assertEqual(x.shape, (2, 64))
        np.testing.assert_array_equal(x[0, :3], [1, 4, 5])
        np.testing.assert_array_equal(y[0, :3], [4, 5, 2])
        np.testing.assert_array_equal(mask.sum(axis=1), [3, 2])
        codes = np.array([0, 1, 2, 3, 4])
        repeats = data.oversample_repeats_by_source(codes, ['nus', 'taskmaster', 'oasst2', 'taskmaster3', 'soda'],
                                                   dict(nus=8, taskmaster=8, oasst2=8, taskmaster3=1))
        np.testing.assert_array_equal(repeats, [8, 8, 8, 1, 1])
        # Unique one-token sequences expose sampler order without any real text.
        tokens, offsets = np.arange(4, 9), np.arange(6)
        def iterator(seed):
            return iter(data.Batcher(tokens, offsets, 2, 64, seed, pool_batches=2, repeats=repeats))
        def signature(batch):
            return tuple(tuple(s) for s in batch)
        a, b = iterator(20260925), iterator(20260925)
        order = [signature(next(a)) for _ in range(20)]
        self.assertEqual(order, [signature(next(b)) for _ in range(20)])
        different = iterator(99)
        self.assertNotEqual(order, [signature(next(different)) for _ in range(20)])
        resumed = iterator(20260925)
        for _ in range(7):
            next(resumed)
        self.assertEqual(order[7:], [signature(next(resumed)) for _ in range(13)])

    def test_schedule_boundaries(self):
        cfg = dict(warmup=200, lr=.002, min_lr_ratio=.1, max_steps=102195)
        self.assertAlmostEqual(lr_at(0, cfg), .00001)
        self.assertAlmostEqual(lr_at(199, cfg), .002)
        self.assertAlmostEqual(lr_at(200, cfg), .002)
        self.assertAlmostEqual(lr_at(102195, cfg), .0002)
        self.assertGreater(lr_at(50000, cfg), lr_at(98000, cfg))


if __name__ == '__main__':
    unittest.main()

"""B4 C+ native-grid, regrid, U-Net and depth-attention tests."""

import os
import tempfile
import unittest
from types import SimpleNamespace

import torch

from config import (
    B4_CPLUS_CKPT_NAME_TEMPLATE,
    GLORYS12V1_DEPTH_LEVELS_28M,
    PARADIGM_2DTO2D,
    get_checkpoint_dir,
    joint_du_unet_depth_tag,
)
from models.b4_cplus import B4CPlusDepthFormer
from models.b4_cplus.regrid import CoordinateFeatureRegrid
from test import _load_joint_du_unet_model
from utils.losses import masked_depth_mean_rmse_loss


DEPTH_INDICES = [0, 4, 9]
DEPTH_VALUES = [GLORYS12V1_DEPTH_LEVELS_28M[index] for index in DEPTH_INDICES]


def tiny_model(**kwargs):
    return B4CPlusDepthFormer(
        depth_values=DEPTH_VALUES,
        d_model=16,
        nhead=4,
        encoder_layers=1,
        decoder_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        native_base_channels=4,
        fusion_channels=8,
        output_patch_size=8,
        base_grid_size=(2, 2),
        **kwargs,
    )


def synthetic_batch(batch_size=1):
    generator = torch.Generator().manual_seed(42)
    return {
        "sst": torch.randn(batch_size, 1, 32, 24, generator=generator),
        "ssh_sss": torch.randn(batch_size, 2, 13, 11, generator=generator),
        "target": torch.randn(
            batch_size, len(DEPTH_VALUES), 17, 19, generator=generator
        ),
        "target_mask": torch.ones(
            batch_size, len(DEPTH_VALUES), 17, 19
        ),
    }


class B4CPlusTest(unittest.TestCase):
    def test_coordinate_regrid_uses_physical_endpoints_and_backpropagates(self):
        feature = torch.arange(12.0).reshape(1, 1, 3, 4).requires_grad_()
        regrid = CoordinateFeatureRegrid(
            lat_range=(0.0, 3.0),
            lon_range=(10.0, 14.0),
            source_cell_centered=True,
        )
        output = regrid(feature, (4, 5))
        self.assertEqual(output.shape, (1, 1, 4, 5))
        # Target endpoints lie outside the source cell centres and therefore
        # use border values instead of silently shifting the physical domain.
        torch.testing.assert_close(output[0, 0, 0, 0], feature[0, 0, 0, 0])
        torch.testing.assert_close(output[0, 0, -1, -1], feature[0, 0, -1, -1])
        output.sum().backward()
        self.assertIsNotNone(feature.grad)
        self.assertGreater(feature.grad.abs().sum().item(), 0.0)

    def test_native_encoder_actual_dataset_shapes(self):
        model = B4CPlusDepthFormer(
            depth_values=DEPTH_VALUES,
            d_model=16,
            nhead=4,
            encoder_layers=1,
            decoder_layers=1,
            dim_feedforward=32,
            dropout=0.0,
            native_base_channels=4,
            fusion_channels=8,
            output_patch_size=8,
            base_grid_size=(2, 2),
        ).eval()
        with torch.no_grad():
            memory, grid_size, _, skips = model.encode_surface(
                torch.randn(1, 1, 480, 320),
                torch.randn(1, 2, 192, 128),
                (289, 193),
            )
        self.assertEqual(grid_size, torch.Size([37, 25]))
        self.assertEqual(memory.shape, (1, 925, 16))
        self.assertEqual(
            [tuple(skip.shape[-2:]) for skip in skips],
            [(289, 193), (145, 97), (73, 49)],
        )
        self.assertEqual([skip.shape[1] for skip in skips], [8, 8, 16])
        with torch.no_grad():
            prediction = model.spatial_decoder(
                torch.randn(1, len(DEPTH_VALUES), 16, 37, 25),
                skips,
                (289, 193),
            )
        self.assertEqual(prediction.shape, (1, len(DEPTH_VALUES), 289, 193))

    def test_forward_backward_and_component_parameter_sum(self):
        batch = synthetic_batch(batch_size=2)
        model = tiny_model().train()
        prediction = model(
            batch["sst"],
            batch["ssh_sss"],
            target=batch["target"],
            teacher_forcing_ratio=1.0,
        )
        self.assertEqual(prediction.shape, batch["target"].shape)
        self.assertTrue(torch.isfinite(prediction).all())
        loss = masked_depth_mean_rmse_loss(
            prediction, batch["target"], batch["target_mask"]
        )
        loss.backward()
        self.assertGreater(
            sum(
                parameter.grad.abs().sum().item()
                for parameter in model.parameters()
                if parameter.grad is not None
            ),
            0.0,
        )
        counts = model.parameter_count_by_component()
        self.assertEqual(
            counts["total"],
            sum(parameter.numel() for parameter in model.parameters()),
        )

    def test_single_head_and_three_feature_skips(self):
        model = tiny_model()
        decoder = model.spatial_decoder
        self.assertEqual(model.model_config()["architecture_version"], 5)
        self.assertFalse(hasattr(decoder, "scale_heads"))
        self.assertFalse(hasattr(decoder, "scale_logits"))
        self.assertEqual(
            sum(
                isinstance(module, torch.nn.Conv2d) and module.out_channels == 1
                for module in decoder.modules()
            ),
            1,
        )

        bottleneck = torch.randn(1, 2, 16, 3, 3, requires_grad=True)
        skips = [
            torch.randn(1, 8, 17, 19, requires_grad=True),
            torch.randn(1, 8, 9, 10, requires_grad=True),
            torch.randn(1, 16, 5, 5, requires_grad=True),
        ]
        prediction = decoder(bottleneck, skips, (17, 19))
        self.assertEqual(prediction.shape, (1, 2, 17, 19))
        prediction.square().sum().backward()
        for skip in skips:
            self.assertIsNotNone(skip.grad)
            self.assertGreater(skip.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(decoder.final_head.weight.grad)
        self.assertGreater(decoder.final_head.weight.grad.abs().sum().item(), 0.0)

        legacy_state = dict(model.state_dict())
        legacy_state["spatial_decoder.scale_logits"] = torch.zeros(3)
        with self.assertRaises(RuntimeError):
            model.load_state_dict(legacy_state)

    def test_single_head_autoregressive_generation(self):
        batch = synthetic_batch()
        model = tiny_model().eval()
        with torch.no_grad():
            prediction = model.generate(
                batch["sst"], batch["ssh_sss"], output_size=(17, 19)
            )
        self.assertEqual(prediction.shape, batch["target"].shape)
        self.assertTrue(torch.isfinite(prediction).all())

    def test_first_depth_cannot_see_future_teacher_forcing_fields(self):
        batch = synthetic_batch()
        model = tiny_model().eval()
        changed_target = batch["target"].clone()
        changed_target[:, 1:] += 100.0
        with torch.no_grad():
            original = model(
                batch["sst"],
                batch["ssh_sss"],
                target=batch["target"],
                teacher_forcing_ratio=1.0,
            )
            changed = model(
                batch["sst"],
                batch["ssh_sss"],
                target=changed_target,
                teacher_forcing_ratio=1.0,
            )
        torch.testing.assert_close(original[:, 0], changed[:, 0])

    def test_depth_decoder_contains_memory_cross_attention(self):
        model = tiny_model()
        self.assertEqual(
            model.depth_decoder.__class__.__module__,
            "models.b4_cplus.decoder",
        )
        self.assertEqual(
            model.depth_embedding.__class__.__module__,
            "models.b4_cplus.embeddings",
        )
        self.assertTrue(model.depth_decoder.layers)
        for layer in model.depth_decoder.layers:
            self.assertIsInstance(
                layer.memory_cross_attention, torch.nn.MultiheadAttention
            )

    def test_bidirectional_attention_lets_shallow_queries_read_deep_queries(self):
        torch.manual_seed(42)
        causal = tiny_model(decoding_mode="parallel").eval()
        bidirectional = tiny_model(
            decoding_mode="parallel", depth_attention="bidirectional"
        ).eval()
        bidirectional.load_state_dict(causal.state_dict())
        query = torch.randn(2, 3, 4, 16)
        memory = torch.randn(2, 4, 16)
        changed = query.clone()
        changed[:, -1, :, :4] += 5
        with torch.no_grad():
            torch.testing.assert_close(
                causal.depth_decoder(query, memory)[:, 0],
                causal.depth_decoder(changed, memory)[:, 0],
            )
            shallow = bidirectional.depth_decoder(query, memory)[:, 0]
            shallow_changed = bidirectional.depth_decoder(changed, memory)[:, 0]
        self.assertFalse(torch.allclose(shallow, shallow_changed))

    def test_parallel_chunking_preserves_predictions_and_gradients(self):
        torch.manual_seed(42)
        kwargs = {"decoding_mode": "parallel", "depth_attention": "bidirectional"}
        full = tiny_model(**kwargs, spatial_decode_chunk_size=0)
        chunked = tiny_model(**kwargs, spatial_decode_chunk_size=2)
        chunked.load_state_dict(full.state_dict())
        self.assertIsNone(chunked.previous_field_embedding)
        batch = synthetic_batch(batch_size=2)
        inputs = (batch["sst"], batch["ssh_sss"])
        with self.assertRaisesRegex(ValueError, "并行解码不接收 target"):
            chunked(*inputs, target=batch["target"])

        depth_counts = []
        hook = chunked.depth_decoder.register_forward_pre_hook(
            lambda _module, args: depth_counts.append(args[0].shape[1])
        )
        reference = full(*inputs, output_size=(17, 19))
        grouped = chunked(*inputs, output_size=(17, 19))
        self.assertEqual(depth_counts, [len(DEPTH_VALUES)])
        hook.remove()
        self.assertEqual(grouped.shape, batch["target"].shape)
        torch.testing.assert_close(grouped, reference, rtol=1e-5, atol=2e-6)

        for output in (reference, grouped):
            masked_depth_mean_rmse_loss(
                output, batch["target"], batch["target_mask"]
            ).backward()
        for (name, parameter), (_, grouped_parameter) in zip(
            full.named_parameters(), chunked.named_parameters()
        ):
            with self.subTest(parameter=name):
                self.assertIsNotNone(grouped_parameter.grad)
                torch.testing.assert_close(
                    parameter.grad, grouped_parameter.grad, rtol=2e-4, atol=2e-6
                )

    def test_structured_checkpoint_round_trip(self):
        for decoding_mode in ("autoregressive", "parallel"):
            with self.subTest(decoding_mode=decoding_mode):
                model = tiny_model(
                    decoding_mode=decoding_mode,
                    depth_attention=(
                        "bidirectional" if decoding_mode == "parallel" else "causal"
                    ),
                ).eval()
                self._check_structured_checkpoint(model)

    def _check_structured_checkpoint(self, model):
        depth_tag = joint_du_unet_depth_tag(DEPTH_INDICES, 28)
        with tempfile.TemporaryDirectory() as temporary_root:
            checkpoint_dir = get_checkpoint_dir(
                PARADIGM_2DTO2D,
                "B4_CPlus",
                base_dir=temporary_root,
                target_var="temperature",
            )
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(
                checkpoint_dir,
                B4_CPLUS_CKPT_NAME_TEMPLATE.format(
                    target_var="temperature", depth_tag=depth_tag
                ),
            )
            metadata = {
                "checkpoint_type": "B4_CPlus",
                "target_var": "temperature",
                "dataset_profile": "glorys12v1_all_size",
                "dataset_num_depths": 28,
                "normalize": True,
                "depth_indices": DEPTH_INDICES,
                "depth_m": DEPTH_VALUES,
                "num_outputs": len(DEPTH_INDICES),
                "depth_tag": depth_tag,
                "normalization_stats": None,
                "model_config": {
                    **model.model_config(),
                    "source_depth_indices": DEPTH_INDICES,
                },
            }
            if model.decoding_mode == "autoregressive":
                metadata["model_config"].pop("decoding_mode")
                metadata["model_config"].pop("spatial_decode_chunk_size")
            torch.save(
                {
                    "format_version": 1,
                    "state_dict": model.state_dict(),
                    "metadata": metadata,
                },
                checkpoint_path,
            )
            args = SimpleNamespace(
                method="B4_CPlus",
                checkpoint=checkpoint_path,
                checkpoint_dir=checkpoint_dir,
                output_dir=temporary_root,
                target_var="temperature",
                dataset_profile="glorys12v1_all_size",
                depth_indices="0,4,9",
            )
            dataset = SimpleNamespace(
                num_depths=28,
                get_normalization_reference=lambda: None,
            )
            loaded, loaded_path, indices, loaded_metadata = (
                _load_joint_du_unet_model(
                    args, torch.device("cpu"), dataset
                )
            )
        self.assertEqual(loaded_path, checkpoint_path)
        self.assertEqual(indices, DEPTH_INDICES)
        self.assertEqual(loaded_metadata["checkpoint_type"], "B4_CPlus")
        self.assertEqual(loaded.model_config(), model.model_config())


if __name__ == "__main__":
    unittest.main()

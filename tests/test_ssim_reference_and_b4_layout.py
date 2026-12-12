import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import numpy as np

import test as evaluation
from config import (
    PARADIGM_2DTO2D, get_2dto2d_filenames, get_checkpoint_dir, get_output_dir,
)
from utils.metrics import compute_day_depth_metrics, masked_ssim
from utils.run_config import existing_train_config_path, model_config_path
from utils.ssim_reference import fit_raw_temperature_ssim_reference


class RawTemperatureSSIMTest(unittest.TestCase):
    def test_exact_finite_training_percentiles_in_requested_depth_order(self):
        profile = "glorys12v1_all_size"
        raw = np.arange(4 * 2 * 3 * 3, dtype=np.float32).reshape(4, 2, 3, 3) - 20
        raw[0, 0, 1, 2] = np.nan
        raw[1, 1, 0, 0] = np.inf
        raw[-1, :, :, :] = 900
        with tempfile.TemporaryDirectory() as directory:
            np.save(Path(directory) / get_2dto2d_filenames("temperature", profile)["target"], raw)
            with mock.patch("utils.ssim_reference.TRAIN_END_DATE", "2002-01-03"):
                stats = fit_raw_temperature_ssim_reference(directory, profile, [1, 0])
                one_layer = fit_raw_temperature_ssim_reference(directory, profile, [0])
        self.assertEqual(stats["fit_end_date"], "2002-01-03")
        for pos, depth in enumerate((1, 0)):
            sample = raw[:3, depth]
            lo, hi = np.percentile(sample[np.isfinite(sample)], [1, 99])
            self.assertAlmostEqual(stats["p01_by_depth"][pos], lo)
            self.assertAlmostEqual(stats["p99_by_depth"][pos], hi)
            self.assertAlmostEqual(stats["data_range_by_depth"][pos], hi - lo)
        self.assertEqual(one_layer["data_range_by_depth"], stats["data_range_by_depth"][1:])

    def test_only_ssim_changes_when_switching_to_raw(self):
        y, x = np.mgrid[:13, :12]
        true = (20 + 0.15 * x + 0.09 * y)[None, None]
        pred = true + 0.5 + 0.02 * y
        mask = np.ones_like(true, dtype=bool)
        mask[..., 3, 4] = False
        climate = np.broadcast_to(18 + 0.14 * x, (12, 1, *x.shape))
        args = (true, pred, mask, [1], climate, [8.0])
        old = compute_day_depth_metrics(*args)
        new = compute_day_depth_metrics(*args, ssim_field="raw")
        expected, _ = masked_ssim(true[0, 0], pred[0, 0], mask[0, 0], 8.0)
        self.assertAlmostEqual(new["ssim"].item(), expected)
        self.assertNotAlmostEqual(new["ssim"].item(), old["ssim"].item())
        for key in old.keys() - {"ssim"}:
            np.testing.assert_array_equal(new[key], old[key])

    def test_salinity_keeps_existing_anomaly_ssim_protocol(self):
        config = evaluation._evaluation_ssim_config(
            SimpleNamespace(target_var="salinity"), {"layer_std": [0.1, 0.2]}, [1],
        )
        self.assertEqual(config["field"], "anomaly")
        np.testing.assert_allclose(config["data_range_by_depth"], [1.2])


class ComparisonRunLayoutTest(unittest.TestCase):
    models = ("Joint_Du_Unet", "Joint_DUViT", "B4_CPlus")

    def test_output_and_checkpoints_flat_for_comparison_models(self):
        for resolver in (get_output_dir, get_checkpoint_dir):
            for model in self.models:
                with self.subTest(resolver=resolver.__name__, model=model):
                    self.assertEqual(
                        resolver(PARADIGM_2DTO2D, model, "/run", "temperature"), "/run"
                    )
            self.assertEqual(
                resolver(PARADIGM_2DTO2D, "B3_DepthFormer", "/run", "temperature"),
                "/run/2dto2d/B3_DepthFormer/temperature",
            )
        for model in self.models:
            for target_var in ("temperature", "salinity"):
                with self.subTest(model=model, target_var=target_var):
                    self.assertEqual(
                        model_config_path("/run", model, "train", target_var, "28depths"),
                        f"/run/{model}_train_config_{target_var}_28depths.json",
                    )

    def test_old_checkpoint_and_train_config_remain_discoverable(self):
        with tempfile.TemporaryDirectory() as directory:
            for model in self.models:
                with self.subTest(model=model):
                    args = SimpleNamespace(
                        method=model, checkpoint=None, checkpoint_dir=directory,
                        target_var="temperature", depth_indices=None,
                    )
                    paths = [Path(p) for p in evaluation._joint_du_unet_checkpoint_candidates(args, 28)]
                    self.assertEqual(paths[0], Path(directory) / f"{model}_temperature_28depths_best.pth")
                    legacy = Path(directory) / "2dto2d" / model / "temperature" / paths[0].name
                    self.assertIn(legacy, paths)

                    config_args = (directory, model, "temperature", "28depths")
                    old_config = model_config_path(
                        directory, model, "train", "temperature", "28depths", legacy_layout=True,
                    )
                    Path(old_config).parent.mkdir(parents=True)
                    Path(old_config).write_text(json.dumps({"paths": {"checkpoint": str(legacy)}}))
                    self.assertEqual(existing_train_config_path(*config_args), old_config)

                    new_config = model_config_path(directory, model, "train", "temperature", "28depths")
                    Path(new_config).write_text(json.dumps({"paths": {"checkpoint": str(paths[0])}}))
                    self.assertEqual(existing_train_config_path(*config_args), new_config)
                    self.assertEqual(
                        existing_train_config_path(*config_args, checkpoint_path=legacy), old_config
                    )


if __name__ == "__main__":
    unittest.main()

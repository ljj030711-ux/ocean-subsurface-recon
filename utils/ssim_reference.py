"""Fixed SSIM scales fitted to raw training temperature, not evaluated fields."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np

from config import DATA_START_DATE, TRAIN_END_DATE, get_2dto2d_filenames


def fit_raw_temperature_ssim_reference(data_dir, dataset_profile, depth_indices):
    """Exact P1/P99 for each requested layer, with one layer in memory at a time."""
    filename = get_2dto2d_filenames("temperature", dataset_profile)["target"]
    path = (Path(data_dir) / filename).resolve()
    source = np.load(path, mmap_mode="r", allow_pickle=False)
    if source.ndim != 4:
        raise ValueError(f"SSIM 温度参考数据需要 (T,D,H,W)，实际：{source.shape}")

    start = date.fromisoformat(DATA_START_DATE)
    end = date.fromisoformat(TRAIN_END_DATE)
    fit_days = min(source.shape[0], (end - start).days + 1)
    if fit_days <= 0:
        raise ValueError(f"没有可用于拟合 SSIM data_range 的训练期温度数据: {path}")

    bounds = []
    for depth_index in depth_indices:
        if not 0 <= depth_index < source.shape[1]:
            raise ValueError(f"SSIM 参考深度索引越界: {depth_index}")
        # Match the dataset's float32 temperature representation. Exclude missing
        # values before taking percentiles; never use filled or normalized fields.
        values = np.empty(fit_days * source.shape[2] * source.shape[3], dtype=np.float32)
        count = 0
        for left in range(0, fit_days, 32):
            block = np.asarray(source[left:min(left + 32, fit_days), depth_index], dtype=np.float32)
            finite = block[np.isfinite(block)]
            values[count:count + finite.size] = finite
            count += finite.size
        if count < 2:
            raise ValueError(f"SSIM 深度索引 {depth_index} 的有效训练温度不足")
        p01, p99 = np.percentile(values[:count], [1, 99], overwrite_input=True)
        if not np.isfinite(p99 - p01) or p99 <= p01:
            raise ValueError(f"SSIM 深度索引 {depth_index} 的训练温度 P99−P1 不是正数")
        bounds.append((float(p01), float(p99)))
        del values

    return {
        "field": "raw_temperature",
        "unit": "degC",
        "data_range": "training_raw_temperature_p99_minus_p01_per_depth",
        "fit_start_date": start.isoformat(),
        "fit_end_date": (start + timedelta(days=fit_days - 1)).isoformat(),
        "fit_target_path": str(path),
        "depth_indices": [int(index) for index in depth_indices],
        "p01_by_depth": [low for low, _ in bounds],
        "p99_by_depth": [high for _, high in bounds],
        "data_range_by_depth": [high - low for low, high in bounds],
    }

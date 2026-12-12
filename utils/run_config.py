"""Utilities for printing and saving reproducible run configs."""

import json
import os
import sys
from datetime import datetime

import numpy as np

from config import DIRECT_OUTPUT_METHODS, PARADIGM_2DTO2D, get_output_dir


def model_config_path(
    output_root,
    model_name,
    stage,
    target_var=None,
    run_tag=None,
    *,
    legacy_layout=False,
):
    directory = get_output_dir(
        PARADIGM_2DTO2D, model_name, output_root, target_var, legacy_layout=legacy_layout,
    )
    var_suffix = (
        f"_{target_var}"
        if model_name.lower() in DIRECT_OUTPUT_METHODS and target_var and not legacy_layout
        else ""
    )
    suffix = f"_{run_tag}" if run_tag else ""
    return os.path.join(
        directory, f"{model_name}_{stage}_config{var_suffix}{suffix}.json"
    )


def existing_train_config_path(
    output_root, model_name, target_var=None, run_tag=None, *, checkpoint_path=None
):
    path = model_config_path(output_root, model_name, "train", target_var, run_tag)
    if model_name.lower() not in DIRECT_OUTPUT_METHODS:
        return path

    legacy = model_config_path(
        output_root, model_name, "train", target_var, run_tag, legacy_layout=True,
    )
    if not os.path.isfile(legacy):
        return path
    if not os.path.isfile(path):
        return legacy
    if checkpoint_path:
        checkpoint_path = os.path.abspath(checkpoint_path)
        for candidate in (path, legacy):
            config = load_run_config(candidate) or {}
            recorded = config.get("paths", {}).get("checkpoint")
            if recorded and os.path.abspath(recorded) == checkpoint_path:
                return candidate
    return path


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def count_model_parameters(model):
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "non_trainable": int(total - trainable),
    }


def load_run_config(config_path):
    if not os.path.exists(config_path):
        return None
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def print_and_save_run_config(title, payload, config_path):
    config = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "command": sys.argv,
        "config_path": config_path,
        **payload,
    }
    config = to_jsonable(config)
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    print("=" * 60)
    print(title)
    print("=" * 60)
    print(json.dumps(config, ensure_ascii=False, indent=2))
    print("=" * 60)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"运行配置已保存至: {config_path}")
    return config

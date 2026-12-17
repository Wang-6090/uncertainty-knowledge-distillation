import copy
import json

import pytest
import torch

from scripts.prepare_cifar100_dropout_pair import (
    CONFIG_NAMES, check_augmented_inputs, export_pair, state_sha, validate_pair,
)
from train import parse_args


@pytest.fixture
def source_config(tmp_path):
    config = vars(parse_args(["train_teacher"]))
    for key in config:
        if key.startswith("alpha_"):
            config[key] = 0.0
    config.update(dataset="cifar100", num_known=60, seed=2196, image_size=64,
                  transform_profile="cifar", batch_size=64, num_workers=4,
                  epochs=15, backbone="resnet34", pretrained=True, dropout=0.2,
                  lr=0.001, weight_decay=0.0001, encoder_lr_scale=1.0,
                  encoder_lr_decay=1.0, alpha_unc=0.1, teacher_ema_decay=0.99,
                  known_only_teacher_data=True, paired_teacher_loader_rng=True,
                  known_split_mode="random", calibration_ratio=0.0,
                  freeze_bn_stats=False, freeze_encoder=False,
                  teacher_ckpt="runs/teacher.pt", best_epoch=99)
    source = tmp_path / "historical.json"
    source.write_text(json.dumps(config), encoding="utf-8")
    return source


def test_export_is_complete_paired_and_avoids_global_checkpoint(source_config, tmp_path):
    configs = export_pair(source_config, tmp_path)
    assert set(configs["t0"]) == set(vars(parse_args(["train_teacher"])))
    assert validate_pair(configs) == ["teacher_ckpt", "training_feature_dropout", "work_dir"]
    assert "best_epoch" not in configs["t0"]
    for arm, name in CONFIG_NAMES.items():
        assert json.loads((tmp_path / name).read_text()) == configs[arm]
        assert configs[arm]["teacher_ckpt"] == configs[arm]["work_dir"] + "/teacher.pt"


def test_replication_export_reserves_known_monitor_and_uses_new_run_root(source_config, tmp_path):
    configs = export_pair(source_config, tmp_path, replication_seed=2197)
    assert validate_pair(configs) == ["teacher_ckpt", "training_feature_dropout", "work_dir"]
    for arm in ("t0", "t1"):
        cfg = configs[arm]
        assert cfg["seed"] == cfg["model_seed"] == 2197
        assert cfg["known_monitor_split"] is True
        assert cfg["split_path"] == "splits/semantic_hard/seed2197/cifar100_60_40_semantic_hard.json"
        assert "replication_s2197_20261217" in cfg["work_dir"]
        assert cfg["teacher_ckpt"] == cfg["work_dir"] + "/teacher.pt"


def test_replication_pair_rejects_different_role_seed(source_config, tmp_path):
    configs = export_pair(source_config, tmp_path, replication_seed=2197)
    configs["t1"]["seed"] = 2198
    with pytest.raises(ValueError, match="same run seed"):
        validate_pair(configs)


def test_pair_rejects_different_monitor_roles(source_config, tmp_path):
    configs = export_pair(source_config, tmp_path)
    configs["t1"]["known_monitor_split"] = True
    with pytest.raises(ValueError, match="identical monitor-split"):
        validate_pair(configs)


@pytest.mark.parametrize("key,value", [("lr", 0.01), ("num_workers", 0),
                                       ("alpha_unc", 0.2), ("epochs", 1)])
def test_extra_treatment_changes_fail(source_config, tmp_path, key, value):
    configs = export_pair(source_config, tmp_path)
    configs["t1"][key] = value
    with pytest.raises(ValueError):
        validate_pair(configs)


def test_common_auxiliary_changes_also_fail(source_config, tmp_path):
    configs = export_pair(source_config, tmp_path)
    for config in configs.values():
        config["alpha_energy"] = 0.1
    with pytest.raises(ValueError, match="auxiliary"):
        validate_pair(configs)


def test_existing_configs_are_not_overwritten(source_config, tmp_path):
    export_pair(source_config, tmp_path)
    with pytest.raises(FileExistsError):
        export_pair(source_config, tmp_path)


def test_augmented_input_mismatch_is_rejected():
    records = {"t0": [{"sha256": "same", "rows": 64}],
               "t1": [{"sha256": "same", "rows": 64}]}
    check_augmented_inputs(records)
    changed = copy.deepcopy(records)
    changed["t1"][0]["sha256"] = "different"
    with pytest.raises(ValueError, match="augmented"):
        check_augmented_inputs(changed)


def test_state_digest_binds_names_shapes_and_values():
    first = torch.nn.Linear(3, 2)
    second = copy.deepcopy(first)
    assert state_sha(first) == state_sha(second)
    with torch.no_grad():
        second.weight[0, 0] += 1
    assert state_sha(first) != state_sha(second)

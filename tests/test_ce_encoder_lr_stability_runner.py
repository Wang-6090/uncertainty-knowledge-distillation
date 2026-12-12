from __future__ import annotations

import pytest

from scripts.run_ce_encoder_lr_stability import (
    ARMS,
    ROOT,
    build_arm_args,
    candidate_split,
    role_manifest,
    validate_recipes,
)


def _recipes():
    return {arm: build_arm_args(arm) for arm in ARMS}


def test_registered_lr_pairs_differ_only_in_scale_and_output_paths():
    recipes = _recipes()
    validate_recipes(recipes)
    for role in ("teacher", "student"):
        low = recipes[f"{role}_lr01"]
        high = recipes[f"{role}_lr1"]
        assert low.encoder_lr_scale == 0.1
        assert high.encoder_lr_scale == 1.0
        assert low.lr == high.lr == 1e-3
        assert low.seed == high.seed == 2199
        assert low.model_seed == high.model_seed == 7319
        assert low.work_dir != high.work_dir


def test_student_lr_pair_has_zero_kd_and_shared_teacher_api_input():
    recipes = _recipes()
    validate_recipes(recipes)
    low, high = recipes["student_lr01"], recipes["student_lr1"]
    assert low.teacher_ckpt == high.teacher_ckpt
    assert low.alpha_kd == high.alpha_kd == 0.0
    assert all(
        getattr(low, key) == 0.0
        for key in vars(low)
        if key.startswith("alpha_") and isinstance(getattr(low, key), (int, float))
    )
    assert all(
        getattr(high, key) == 0.0
        for key in vars(high)
        if key.startswith("alpha_") and isinstance(getattr(high, key), (int, float))
    )
    assert low.dedicated_student_loader_rng and high.dedicated_student_loader_rng


def test_recipe_validation_rejects_nonzero_auxiliary_loss():
    recipes = _recipes()
    recipes["student_lr01"].alpha_kd = 0.1
    with pytest.raises(ValueError, match="active loss coefficients"):
        validate_recipes(recipes)


def test_recipe_validation_rejects_pair_drift():
    recipes = _recipes()
    recipes["teacher_lr1"].batch_size = 32
    with pytest.raises(ValueError, match="differs outside"):
        validate_recipes(recipes)


def test_role_manifest_uses_training_config_hash_keys():
    manifest = role_manifest(candidate_split(ROOT / "data"))
    assert set(manifest["hashes"]) == {"train", "val", "monitor"}
    assert manifest["counts"] == {"train": 27000, "selection": 1500, "monitor": 1500}

from scripts.run_born_again_fresh_split_gcd_confirmation_s2202 import (
    expected_discovery_settings,
    extract_discovery_summary,
    registered_base_args,
    validate_registered_recipe,
)


def test_gcd_confirmation_uses_historical_fixed_pipeline_settings():
    settings = expected_discovery_settings()
    assert settings["score_mode"] == "max_softmax"
    assert settings["threshold_policy"] == "known_coverage"
    assert settings["target_known_coverage"] == 0.95
    assert settings["cluster_k"] == "auto"
    assert settings["cluster_selection"] == "silhouette"
    assert settings["cluster_feature"] == "projection_pca"
    assert settings["cluster_pca_dim"] == 32
    assert settings["max_auto_clusters"] == 50


def test_discovery_summary_keeps_candidate_and_oracle_results_separate():
    source = {
        "cluster_candidate_purity": 0.3,
        "cluster_candidate_unknown_recall": 0.2,
        "cluster_unknown_only_nmi": 0.4,
        "cluster_all_unknown_oracle_nmi": 0.5,
        "cluster_k_abs_error": 5,
    }
    summary = extract_discovery_summary(source)
    assert summary["cluster_candidate_purity"] == 0.3
    assert summary["cluster_candidate_unknown_recall"] == 0.2
    assert summary["cluster_unknown_only_nmi"] == 0.4
    assert summary["cluster_all_unknown_oracle_nmi"] == 0.5
    assert summary["cluster_k_abs_error"] == 5


def test_seed_specific_recipe_validator_delegates_to_base_validator_without_recursion():
    args = registered_base_args("train_student", "student", 0.0)
    validate_registered_recipe(args, "student", 0.0)
    assert args.encoder_lr_scale == 0.1
    assert args.fail_on_collapsed_known_features is True

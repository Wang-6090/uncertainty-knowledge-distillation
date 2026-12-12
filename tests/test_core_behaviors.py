from __future__ import annotations

import math
import json
import sys
import tempfile
import unittest
import inspect
import copy
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from novel_discovery.losses import (
    selection_conditional_known_prior,
    pu_unknown_feature_boundary_loss,
    discovery_unknown_loss,
    angular_margin_loss,
    proxy_anchor_loss,
    hard_proxy_margin_loss,
    reciprocal_point_loss,
    known_pseudo_label_consistency_loss,
    energy_margin_loss,
    per_sample_energy_margin_loss,
    proxy_contrastive_loss,
    supervised_contrastive_loss,
    superclass_aware_supervised_contrastive_loss,
    weighted_energy_margin_loss,
    weighted_unknown_bce,
    uncertainty_weights,
    unknown_feature_margin_loss,
    pu_unknown_feature_margin_loss,
    unknown_feature_separation_loss,
    unknown_feature_boundary_loss,
    knn_support_boundary_loss,
    pu_knn_support_boundary_loss,
    signed_pu_knn_support_boundary_loss,
    objectosphere_loss,
    uncertainty_separation_loss,
    nnpu_known_uncertainty_loss,
    outlier_exposure_uniform_loss,
    prototype_repulsion_loss,
    supervised_center_loss,
    supervised_radius_loss,
    supervised_center_margin_loss,
    feature_cross_covariance_loss,
    relational_distance_distillation_loss,
    confidence_gated_relational_distance_distillation_loss,
    teacher_uncertainty_distillation_loss,
    sample_episode_pseudo_novel_mask,
    episode_pseudo_novel_rejection_loss,
    mixup_classification_loss,
    mixup_confidence_uncertainty_loss,
)
from scripts.analyze_classwise_open_errors import _threshold_by_sample
from scripts.audit_discovery_candidate_pool import (
    extract_deterministic_audit_outputs,
    select_dual_representation_candidates,
    select_knn_classifier_disagreement_candidates,
    select_knn_vote_entropy_candidates,
    select_rank_fused_boundary_candidates,
    select_shared_support_veto_candidates,
    select_validation_classwise_percentile_candidates,
    select_class_balanced_candidates,
    summarize_classwise,
    validation_class_percentile_candidates,
    validation_class_threshold_candidates,
)
from scripts.audit_validation_threshold_stability import audit as audit_validation_threshold_stability
from scripts.run_rejection_relational_kd_pair import complete_teacher_artifacts
from novel_discovery.data import (
    build_outlier_dataset,
    build_transforms,
    build_data_bundle,
    build_open_validation_and_discovery,
    dataset_source_keys,
    dataset_source_indices,
    make_class_split,
    limit_dataset,
    split_known_indices,
    split_known_for_discovery,
    split_validation_for_calibration,
    OpenSetImageFolder,
    OpenSetCIFAR100,
    _known_labels,
    _known_flags,
    known_proportion,
    unknown_subset,
    validate_class_split,
)
from scripts.make_cifar100_splits import build_protocols
from scripts.analyze_feature_overlap import _class_centroids, _distribution_summary
from scripts.analyze_error_neighborhoods import (
    _knn_neighbors,
    _summarize_group,
    parse_args as parse_error_neighborhood_args,
)
from novel_discovery.pipeline import (
    calibration_diagnostics,
    attach_knn_distances,
    estimate_classwise_knn_radii,
    attach_vim_residual,
    compute_mahalanobis_distance,
    compute_gaussian_nll,
    compute_openmax_score,
    compute_reciprocal_score,
    compute_relative_mahalanobis_distance,
    empirical_rank_normalize_numpy,
    calibrate_coverage_threshold,
    compute_open_score,
    compute_hierarchical_entropy,
    compute_discovery_candidate_weights,
    compute_discovery_consensus_weights,
    evaluate_cluster_candidates,
    filter_discovery_candidates_by_neighbors,
    fit_score_normalization,
    run_discovery,
    calibrate_class_thresholds,
    calibrate_open_threshold,
    purify_candidate_mask,
    candidate_purification_score,
    select_cluster_candidate_mask,
    evaluate_candidate_purification,
    select_discovery_candidates,
    select_mc_epistemic_plus_head_candidates,
    select_support_distance_candidates,
    select_support_boundary_candidates,
    aggregate_cross_view_candidate_masks,
    select_confident_boundary_candidates,
    select_joint_candidates,
    compute_joint_candidate_weights,
    update_ema_model,
    collect_classwise_knn_support,
    compute_uncertainty_pu_unlabeled_weights,
    train_one_epoch_student,
    train_one_epoch_teacher,
    teacher_kd_uncertainty,
    weighted_discovery_view_loss,
    synthesize_virtual_outliers,
    synthesize_gaussian_virtual_outliers,
    synthesize_interclass_virtual_outliers,
    fit_feature_rejector,
    ClassHoldoutRejectorEnsemble,
    fit_class_holdout_rejector_ensemble,
    fit_virtual_outlier_rejector,
    fit_known_support_rejector,
    attach_known_support_score,
    fit_known_conformal_support_rejector,
    attach_known_conformal_support_score,
    fit_pu_feature_rejector,
    fit_nnpu_feature_rejector,
    nnpu_binary_risk,
    attach_feature_rejector_score,
    build_rejector_features,
    power_novelty_weights,
    cross_view_min_uncertainty,
    uncertainty_pu_predictions,
    pseudo_forward_from_features,
    score_distribution_overlap,
    compute_encoder_gradient_diagnostics,
    compute_parameter_gradient_diagnostics,
    project_auxiliary_gradient_against_reference,
    project_auxiliary_gradients_componentwise_against_reference,
)
from train import (
    build_bundle_from_args,
    build_known_only_teacher_bundle,
    build_student_train_loader,
    validate_teacher_mixup_configuration,
    validate_teacher_ema_configuration,
    build_encoder_optimizer_groups,
    initialize_novel_head_kmeans,
    load_checkpoint,
    parse_args,
    scheduled_decay_scale,
    scheduled_weight,
    save_checkpoint,
    save_command_config,
    validate_rejector_configuration,
    validate_effective_score_configuration,
    discovery_training_requirements,
    resolve_mixed_pool_known_prior,
    resolve_joint_known_class_prior,
    rejector_protocol_metadata,
    effective_score_protocol_metadata,
)
from scripts.run_score_mode_audit import VALID_REJECTOR_FEATURE_MODES
from novel_discovery.models import build_model, freeze_batchnorm_stats
from novel_discovery.joint_discovery import (
    balanced_assignments,
    global_balanced_assignments,
    joint_discovery_loss,
)
from novel_discovery.pipeline import select_single_view_discovery_candidates


class MixedPoolPriorProtocolTest(unittest.TestCase):
    def test_pu_prior_must_be_explicit_and_valid(self):
        self.assertIsNone(
            parse_args(["train_student"]).discovery_uncertainty_known_prior
        )
        self.assertAlmostEqual(resolve_mixed_pool_known_prior("0.2"), 0.2)
        for invalid in (None, "auto", "not-a-number", "0", "1", "-0.1"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    resolve_mixed_pool_known_prior(invalid)

    def test_joint_prior_aware_assignments_require_explicit_protocol_prior(self):
        args = parse_args(
            [
                "train_student",
                "--joint-discovery",
                "--joint-space",
                "unified",
                "--joint-prior-aware-assignments",
                "--discovery-pool-mode",
                "mixed",
            ]
        )
        with self.assertRaisesRegex(ValueError, "explicit"):
            resolve_joint_known_class_prior(args)
        args.discovery_uncertainty_known_prior = "0.2"
        self.assertAlmostEqual(resolve_joint_known_class_prior(args), 0.2)

    def test_joint_prior_aware_assignments_validate_objective_and_space(self):
        args = parse_args(
            ["train_student", "--joint-prior-aware-assignments"]
        )
        with self.assertRaisesRegex(ValueError, "joint-discovery"):
            resolve_joint_known_class_prior(args)
        args.joint_discovery = True
        with self.assertRaisesRegex(ValueError, "unified"):
            resolve_joint_known_class_prior(args)

    def test_joint_prior_resolution_does_not_change_equal_mass_default(self):
        args = parse_args(["train_student"])
        self.assertIsNone(resolve_joint_known_class_prior(args))

    def test_global_joint_assignments_use_same_known_class_prior_for_both_views(self):
        first_known = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        second_known = first_known.flip(0)
        first_novel = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        second_novel = first_novel.flip(0)
        expected_marginal = torch.tensor([0.1, 0.1, 0.4, 0.4])

        with patch(
            "novel_discovery.joint_discovery.global_balanced_assignments",
            side_effect=lambda logits, **kwargs: logits.softmax(dim=-1),
        ) as assign:
            joint_discovery_loss(
                first_features=torch.randn(2, 3),
                second_features=torch.randn(2, 3),
                first_logits=first_novel,
                second_logits=second_novel,
                first_known_logits=first_known,
                second_known_logits=second_known,
                global_assignment=True,
                known_class_prior=0.2,
            )

        self.assertEqual(assign.call_count, 2)
        for call in assign.call_args_list:
            torch.testing.assert_close(call.kwargs["class_marginal"], expected_marginal)

    def test_sinkhorn_respects_prior_with_and_without_memory(self):
        expected_marginal = torch.tensor([0.1, 0.1, 0.4, 0.4])
        logits = torch.zeros(4, 4)
        direct = balanced_assignments(
            logits, iterations=20, class_marginal=expected_marginal
        )
        with_memory = global_balanced_assignments(
            logits[:2],
            memory_logits=logits[2:],
            iterations=20,
            class_marginal=expected_marginal,
        )

        torch.testing.assert_close(direct.mean(dim=0), expected_marginal)
        torch.testing.assert_close(
            with_memory,
            expected_marginal.unsqueeze(0).expand_as(with_memory),
        )


class RiskDiversityPurificationTest(unittest.TestCase):
    def _outputs(self, features):
        features = np.asarray(features, dtype=np.float32)
        count = len(features)
        return {
            "features": features,
            "entropy": np.zeros(count, dtype=np.float32),
        }

    def test_keep_ratio_one_preserves_detector_candidates(self):
        outputs = self._outputs([[1, 0], [0, 1], [-1, 0], [0, -1]])
        mask = np.asarray([True, False, True, True])
        purified, report = purify_candidate_mask(
            outputs,
            mask,
            mode="risk_diversity",
            keep_ratio=1.0,
            open_score=np.asarray([0.9, 0.1, 0.8, 0.7]),
        )
        np.testing.assert_array_equal(purified, mask)
        self.assertEqual(report["before_count"], 3)
        self.assertEqual(report["after_count"], 3)

    def test_selection_count_and_result_are_deterministic(self):
        outputs = self._outputs(
            [[1, 0], [0.99, 0.01], [0, 1], [-1, 0], [0, -1]]
        )
        mask = np.ones(5, dtype=bool)
        scores = np.asarray([0.95, 0.94, 0.70, 0.65, 0.60])
        first, _ = purify_candidate_mask(
            outputs, mask, mode="risk_diversity", keep_ratio=0.6, open_score=scores
        )
        second, _ = purify_candidate_mask(
            outputs, mask, mode="risk_diversity", keep_ratio=0.6, open_score=scores
        )
        np.testing.assert_array_equal(first, second)
        self.assertEqual(int(first.sum()), 3)
        self.assertTrue(first[0])

    def test_selection_does_not_require_identity_labels(self):
        outputs = self._outputs([[1, 0], [0, 1], [-1, 0], [0, -1]])
        mask = np.ones(4, dtype=bool)
        purified, _ = purify_candidate_mask(
            outputs,
            mask,
            mode="risk_diversity",
            keep_ratio=0.5,
            open_score=np.asarray([0.8, 0.7, 0.6, 0.5]),
        )
        self.assertEqual(int(purified.sum()), 2)


class ClassHoldoutRejectorTest(unittest.TestCase):
    def setUp(self):
        self.known_outputs = {
            "features": np.asarray(
                [
                    [1.0, 0.0],
                    [0.9, 0.1],
                    [0.0, 1.0],
                    [0.1, 0.9],
                    [-1.0, 0.0],
                    [-0.9, -0.1],
                ],
                dtype=np.float32,
            ),
            "labels": np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int64),
        }

    def test_requires_at_least_two_known_classes(self):
        one_class = {
            "features": self.known_outputs["features"][:2],
            "labels": np.asarray([4, 4], dtype=np.int64),
        }
        with self.assertRaisesRegex(ValueError, "at least two known classes"):
            fit_class_holdout_rejector_ensemble(one_class)

    def test_fits_one_fold_per_known_class_and_aggregates_scores(self):
        rejector = fit_class_holdout_rejector_ensemble(
            self.known_outputs, seed=17
        )
        self.assertIsInstance(rejector, ClassHoldoutRejectorEnsemble)
        np.testing.assert_array_equal(rejector.holdout_classes_, [0, 1, 2])
        self.assertEqual(len(rejector.rejectors_), 3)
        values = np.asarray([[0.8, 0.2], [-0.8, -0.2]], dtype=np.float32)
        first = rejector.decision_function(values)
        second = rejector.decision_function(values)
        self.assertEqual(first.shape, (2,))
        np.testing.assert_allclose(first, second)
        self.assertEqual(rejector.predict_proba(values).shape, (2, 2))

    def test_limits_folds_without_using_discovery_inputs(self):
        rejector = fit_class_holdout_rejector_ensemble(
            self.known_outputs, max_classes=2, seed=3
        )
        np.testing.assert_array_equal(rejector.holdout_classes_, [0, 1])
        with self.assertRaises(ValueError):
            fit_class_holdout_rejector_ensemble(
                self.known_outputs, feature_mode="uncertainty_augmented"
            )


class SelectionConditionalPriorTest(unittest.TestCase):
    def test_mc_epistemic_plus_head_uses_a_fixed_budget_and_raw_sum(self):
        epistemic = torch.tensor([0.0, 0.9, 0.1, 0.8])
        head = torch.tensor([0.9, 0.0, 0.2, 0.1])
        mask = select_mc_epistemic_plus_head_candidates(epistemic, head, ratio=0.5)
        self.assertEqual(int(mask.sum()), 2)
        self.assertEqual(mask.tolist(), [True, False, False, True])

    def test_mc_epistemic_plus_head_rejects_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, "aligned"):
            select_mc_epistemic_plus_head_candidates(torch.ones(2), torch.ones(3))
        with self.assertRaisesRegex(ValueError, "ratio"):
            select_mc_epistemic_plus_head_candidates(torch.ones(2), torch.ones(2), ratio=0)

    def test_single_view_candidate_gating_is_explicit_and_opt_in(self):
        self.assertFalse(parse_args(["train_student"]).discovery_single_view_candidate_gating)
        args = parse_args([
            "train_student", "--discovery-single-view-candidate-gating"
        ])
        self.assertTrue(args.discovery_single_view_candidate_gating)
        self.assertIn(
            "discovery_single_view_candidate_gating",
            inspect.signature(train_one_epoch_student).parameters,
        )

    def test_recovers_selected_known_prior(self):
        value = selection_conditional_known_prior(0.2, 0.1, 0.14)
        self.assertAlmostEqual(float(value), 0.2 * 0.1 / 0.14, places=6)

    def test_rejects_mismatched_or_empty_selection_rate(self):
        with self.assertRaises(ValueError):
            selection_conditional_known_prior(0.2, 0.1, 0.0)
        with self.assertRaises(ValueError):
            selection_conditional_known_prior(0.2, 0.9, 0.1)

    def test_single_view_shared_candidate_rule_is_deterministic(self):
        output = {
            "logits": torch.tensor([[4.0, 0.0], [0.0, 4.0], [1.0, 1.0]]),
            "uncertainty": torch.tensor([0.0, 0.0, 1.0]),
            "features": torch.eye(3, 2),
        }
        mask = select_single_view_discovery_candidates(
            output,
            candidate_space="shared",
            ratio=1.0 / 3.0,
            mode="entropy_uncertainty",
            prototypes=torch.eye(2),
        )
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(int(mask.sum()), 1)
        self.assertTrue(bool(mask[-1]))


class CandidatePoolClasswiseAuditTest(unittest.TestCase):
    def test_rank_fused_boundary_selector_respects_fixed_budget(self):
        logits = torch.tensor(
            [[4.0, 0.0], [3.0, 0.0], [0.0, 4.0], [0.0, 3.0],
             [1.0, 1.0], [2.0, 1.0], [1.0, 2.0], [1.5, 1.5]]
        )
        uncertainty = torch.linspace(0.0, 0.7, len(logits))
        features = F.normalize(torch.tensor(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9],
             [0.7, 0.7], [0.8, 0.2], [0.2, 0.8], [0.6, 0.6]]
        ), dim=-1)
        support_bank = {
            "features_by_class": [features[:2], features[2:4]],
            "radii": torch.tensor([0.2, 0.2]),
        }
        mask = select_rank_fused_boundary_candidates(
            logits, uncertainty, features, support_bank, ratio=0.25
        )
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(int(mask.sum()), 2)


class ValidationThresholdStabilityAuditTest(unittest.TestCase):
    def test_classwise_oob_reports_lower_coverage_and_global_fallback(self):
        scores = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        predicted_classes = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2])
        result = audit_validation_threshold_stability(
            scores,
            target=0.95,
            repeats=200,
            seed=17,
            predicted_classes=predicted_classes,
            classwise_min_samples=3,
        )
        self.assertEqual(result["sample_count"], 10)
        self.assertAlmostEqual(result["full_sample_acceptance"], 0.9)
        self.assertIn("out_of_bag_known_acceptance", result["class_conditional_q95"])
        self.assertGreater(
            result["out_of_bag_known_acceptance"]["valid_repeats"], 0
        )
        self.assertGreaterEqual(
            result["class_conditional_q95"]["full_sample_acceptance"], 0.0
        )
        fallback_result = audit_validation_threshold_stability(
            scores,
            target=0.95,
            repeats=20,
            seed=17,
            predicted_classes=predicted_classes,
            classwise_min_samples=20,
        )
        self.assertAlmostEqual(
            fallback_result["class_conditional_q95"]["full_sample_acceptance"],
            fallback_result["full_sample_acceptance"],
        )

    def test_audit_extraction_uses_deterministic_eval_forward(self):
        class DropoutModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dropout = torch.nn.Dropout(p=0.9)

            def forward(self, images):
                features = self.dropout(images)
                return {
                    "logits": features,
                    "uncertainty": features[:, 0],
                    "features": features,
                    "rejection_features": features + 1.0,
                    "rejection_logits": features - 1.0,
                }

        model = DropoutModel().train()
        batch = (
            torch.ones(4, 2),
            torch.tensor([0, 1, 0, 1]),
            torch.tensor([10, 11, 12, 13]),
            torch.tensor([True, True, False, False]),
            torch.arange(4),
        )
        first = extract_deterministic_audit_outputs(model, [batch], "cpu")
        second = extract_deterministic_audit_outputs(model, [batch], "cpu")

        self.assertFalse(model.training)
        self.assertIn("rejection_features", first)
        self.assertIn("rejection_logits", first)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])

    def test_reports_per_novel_class_recall_and_known_selection_rate(self):
        raw_labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        is_known = np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=bool)
        selected = np.array([1, 0, 0, 1, 1, 0, 0, 0], dtype=bool)

        report = summarize_classwise(selected, raw_labels, is_known)

        self.assertEqual(report["novel_recall_summary"]["classes"], 1)
        self.assertEqual(report["novel_recall_summary"]["zero_recall_classes"], 1)
        self.assertEqual(report["novel_recall_by_raw_label"]["3"]["recall"], 0.0)
        self.assertEqual(
            report["known_selection_rate_by_raw_label"]["0"]["selection_rate"],
            0.5,
        )
        with self.assertRaises(ValueError):
            summarize_classwise(selected[:2], raw_labels, is_known)

    def test_class_balanced_audit_selector_respects_budget_and_predicted_bins(self):
        logits = torch.tensor(
            [[5.0, 0.0, 0.0, 0.0], [4.0, 1.0, 0.0, 0.0],
             [1.0, 5.0, 0.0, 0.0], [1.0, 4.0, 0.0, 0.0],
             [0.0, 0.0, 5.0, 0.0], [0.0, 0.0, 4.0, 1.0],
             [0.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 4.0],
             [2.0, 2.0, 0.0, 0.0], [2.0, 0.0, 2.0, 0.0],
             [0.0, 2.0, 0.0, 2.0], [0.0, 0.0, 2.0, 2.0]],
        )
        uncertainty = torch.linspace(0.0, 1.0, logits.size(0))
        mask = select_class_balanced_candidates(logits, uncertainty, ratio=1 / 3)

        self.assertEqual(int(mask.sum()), 4)
        selected_bins = torch.bincount(logits.argmax(dim=-1)[mask], minlength=4)
        self.assertTrue(torch.all(selected_bins <= 1))

    def test_validation_class_threshold_uses_only_classwise_validation_risk(self):
        validation_logits = np.array([[5.0, 0.0], [4.0, 0.0]] * 12)
        validation_uncertainty = np.zeros(len(validation_logits))
        pool_logits = np.array([[0.1, 0.0], [0.0, 0.1], [4.0, 0.0]])
        pool_uncertainty = np.zeros(len(pool_logits))

        mask, report = validation_class_threshold_candidates(
            validation_logits,
            validation_uncertainty,
            pool_logits,
            pool_uncertainty,
            coverage=0.95,
        )

        np.testing.assert_array_equal(mask, np.array([True, True, False]))
        self.assertEqual(report["target_known_coverage"], 0.95)
        self.assertEqual(report["fallback_classes"], [1])

    def test_validation_class_percentile_selector_keeps_fixed_budget(self):
        validation_logits = np.array([[5.0, 0.0], [4.0, 0.0]] * 12)
        validation_uncertainty = np.zeros(len(validation_logits))
        pool_logits = np.array(
            [[4.5, 0.0], [3.5, 0.0], [0.0, 3.0], [0.0, 2.0],
             [2.0, 2.0], [2.2, 2.0], [2.0, 2.2], [2.2, 2.2]],
        )
        pool_uncertainty = np.zeros(len(pool_logits))

        mask, report = validation_class_percentile_candidates(
            validation_logits,
            validation_uncertainty,
            pool_logits,
            pool_uncertainty,
            ratio=0.25,
        )

        self.assertEqual(int(mask.sum()), 2)
        self.assertEqual(report["selected_count"], 2)
        self.assertEqual(report["predicted_classes_with_global_fallback"], [1])


class ClasswiseThresholdAuditTest(unittest.TestCase):
    def test_scalar_threshold_is_broadcast_per_sample(self):
        actual = _threshold_by_sample(2.5, np.array([0, 1, 0]), 3)
        np.testing.assert_array_equal(actual, np.array([2.5, 2.5, 2.5]))

    def test_class_threshold_uses_predicted_class(self):
        actual = _threshold_by_sample(
            np.array([1.0, 2.0, 3.0]), np.array([2, 0, 1]), 3
        )
        np.testing.assert_array_equal(actual, np.array([3.0, 1.0, 2.0]))

    def test_class_threshold_clips_out_of_range_prediction(self):
        actual = _threshold_by_sample(np.array([1.0, 2.0]), np.array([-1, 4]), 2)
        np.testing.assert_array_equal(actual, np.array([1.0, 2.0]))


class EncoderGradientDiagnosticsTest(unittest.TestCase):
    def test_parameter_group_audit_isolated_and_coefficient_aware(self):
        encoder = torch.tensor([1.0, 2.0], requires_grad=True)
        rejection = torch.tensor([2.0, -1.0], requires_grad=True)
        diagnostics = compute_parameter_gradient_diagnostics(
            {
                "active": (rejection ** 2).sum() * 0.5,
                "disabled": (rejection ** 2).sum() * 0.0,
                "encoder_only": (encoder ** 2).sum(),
            },
            [rejection],
            prefix="rejection",
        )
        self.assertGreater(diagnostics["grad_norm_rejection_active"], 0.0)
        self.assertEqual(diagnostics["grad_norm_rejection_disabled"], 0.0)
        self.assertEqual(diagnostics["grad_norm_rejection_encoder_only"], 0.0)
        self.assertIsNone(rejection.grad)

    def test_reports_norms_and_cosines_without_changing_gradients(self):
        first = torch.tensor([1.0, 2.0], requires_grad=True)
        second = torch.tensor([2.0, -1.0], requires_grad=True)
        losses = {
            "ce": (first ** 2).sum(),
            "kd": (first * second).sum(),
            "supcon": (second ** 2).sum(),
        }
        diagnostics = compute_encoder_gradient_diagnostics(
            losses, [first, second]
        )

        self.assertAlmostEqual(
            diagnostics["grad_norm_ce"], 2.0 * math.sqrt(5.0), places=6
        )
        self.assertAlmostEqual(
            diagnostics["grad_norm_kd"], math.sqrt(10.0), places=6
        )
        self.assertAlmostEqual(
            diagnostics["grad_norm_supcon"], 2.0 * math.sqrt(5.0), places=6
        )
        self.assertIn("grad_cos_ce_kd", diagnostics)
        self.assertIn("grad_cos_ce_supcon", diagnostics)
        self.assertIn("grad_cos_ce_discovery_uncertainty_feature_margin", diagnostics)
        self.assertIn("grad_cos_ce_discovery_knn_boundary", diagnostics)
        self.assertIsNone(first.grad)
        self.assertIsNone(second.grad)

    def test_unconnected_and_zero_losses_are_reported_as_zero(self):
        feature = torch.tensor([1.0, -2.0], requires_grad=True)
        unrelated = torch.tensor(3.0, requires_grad=True)
        diagnostics = compute_encoder_gradient_diagnostics(
            {
                "ce": (feature ** 2).sum(),
                "kd": unrelated,
                "supcon": torch.zeros((), requires_grad=True),
            },
            [feature],
        )

        self.assertGreater(diagnostics["grad_norm_ce"], 0.0)
        self.assertEqual(diagnostics["grad_norm_kd"], 0.0)
        self.assertEqual(diagnostics["grad_norm_supcon"], 0.0)
        self.assertEqual(diagnostics["grad_cos_ce_kd"], 0.0)
        self.assertEqual(diagnostics["grad_cos_ce_supcon"], 0.0)

    def test_empty_parameter_list_returns_zero_diagnostics(self):
        loss = torch.tensor(1.0, requires_grad=True)
        diagnostics = compute_encoder_gradient_diagnostics({"ce": loss}, [])
        self.assertEqual(diagnostics["grad_norm_ce"], 0.0)
        self.assertEqual(diagnostics["grad_cos_ce_kd"], 0.0)


class ErrorNeighborhoodAuditTest(unittest.TestCase):
    def test_checkpoint_names_are_configurable_and_legacy_defaults_remain(self):
        required = [
            "--split-path", "split.json",
            "--five-epoch-ckpt", "first.pt",
            "--five-epoch-detail-dir", "first_report",
            "--ten-epoch-ckpt", "second.pt",
            "--ten-epoch-detail-dir", "second_report",
        ]
        defaults = parse_error_neighborhood_args(required)
        self.assertEqual(defaults.first_name, "five_epoch")
        self.assertEqual(defaults.second_name, "ten_epoch")

        named = parse_error_neighborhood_args(
            [*required, "--first-name", "control", "--second-name", "treatment"]
        )
        self.assertEqual(named.first_name, "control")
        self.assertEqual(named.second_name, "treatment")

    def test_knn_neighbors_respects_similarity_order_and_batches(self):
        bank = np.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
        labels = np.asarray([4, 8, 9])
        query = np.asarray([[0.9, 0.1], [-0.1, 0.9]], dtype=np.float32)
        neighbor_labels, similarities = _knn_neighbors(query, bank, labels, k=2, batch_size=1)
        np.testing.assert_array_equal(neighbor_labels, [[4, 8], [8, 9]])
        self.assertGreater(similarities[0, 0], similarities[0, 1])
        self.assertGreater(similarities[1, 0], similarities[1, 1])

    def test_group_summary_handles_empty_and_reports_predicted_class_support(self):
        pred = np.asarray([2, 2, 5])
        labels = np.asarray([[2, 2, 3], [1, 2, 4], [5, 6, 7]])
        sims = np.asarray([[0.9, 0.8, 0.7], [0.8, 0.7, 0.6], [0.9, 0.8, 0.7]])
        empty = _summarize_group(np.asarray([False, False, False]), pred, labels, sims, 3)
        self.assertEqual(empty, {"count": 0})
        summary = _summarize_group(np.asarray([True, True, False]), pred, labels, sims, 3)
        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["top1_neighbor_matches_predicted_class"], 0.5)
        self.assertAlmostEqual(summary["mean_topk_purity_for_predicted_class"], 0.5)


class _RandomWorkerDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 31

    def __getitem__(self, index):
        return torch.tensor(index), torch.rand(())


class CommandLineTest(unittest.TestCase):

    def test_dedicated_student_loader_rng_is_opt_in_and_reproducible(self):
        self.assertFalse(parse_args(["train_student"]).dedicated_student_loader_rng)
        args = parse_args([
            "train_student", "--seed", "2189", "--dedicated-student-loader-rng",
            "--batch-size", "7", "--num-workers", "0",
        ])
        dataset = torch.utils.data.TensorDataset(torch.arange(31))

        def order(seed, perturb_global_rng=False):
            local_args = copy.copy(args)
            local_args.seed = seed
            if perturb_global_rng:
                torch.rand(97)
            loader = build_student_train_loader(dataset, local_args)
            return torch.cat([batch[0] for batch in loader])

        first = order(2189)
        replay = order(2189, perturb_global_rng=True)
        other_seed = order(2190)
        self.assertTrue(torch.equal(first, replay))
        self.assertFalse(torch.equal(first, other_seed))

        worker_args = copy.copy(args)
        worker_args.num_workers = 2
        worker_first = list(build_student_train_loader(_RandomWorkerDataset(), worker_args))
        torch.rand(113)
        worker_replay = list(build_student_train_loader(_RandomWorkerDataset(), worker_args))
        self.assertTrue(torch.equal(torch.cat([batch[0] for batch in worker_first]),
                                    torch.cat([batch[0] for batch in worker_replay])))
        self.assertTrue(torch.equal(torch.cat([batch[1] for batch in worker_first]),
                                    torch.cat([batch[1] for batch in worker_replay])))

    def test_student_loader_keeps_legacy_global_rng_when_flag_is_off(self):
        args = parse_args([
            "train_student", "--seed", "2189", "--batch-size", "7", "--num-workers", "0",
        ])
        loader = build_student_train_loader(
            torch.utils.data.TensorDataset(torch.arange(31)), args,
        )
        self.assertIsNone(loader.generator)

    def test_teacher_mixup_is_opt_in_and_default_off(self):
        self.assertEqual(parse_args(["train_teacher"]).mixup_alpha, 0.0)
        self.assertAlmostEqual(
            parse_args(["train_teacher", "--mixup-alpha", "0.2"]).mixup_alpha,
            0.2,
        )
        self.assertFalse(parse_args(["train_teacher"]).known_only_teacher_data)
        self.assertEqual(parse_args(["train_teacher"]).cifar_randaugment_ops, 0)
        self.assertEqual(parse_args(["train_teacher"]).teacher_ema_decay, 0.0)
        self.assertFalse(parse_args(["train_teacher"]).paired_teacher_loader_rng)
        self.assertTrue(
            parse_args(["train_teacher", "--known-only-teacher-data"]).known_only_teacher_data
        )

    def test_teacher_mixup_preflight_requires_known_only_compatible_recipe(self):
        valid = parse_args([
            "train_teacher", "--mixup-alpha", "0.2", "--known-only-teacher-data",
        ])
        validate_teacher_mixup_configuration(valid)
        with self.assertRaisesRegex(ValueError, "known-only-teacher-data"):
            validate_teacher_mixup_configuration(
                parse_args(["train_teacher", "--mixup-alpha", "0.2"])
            )
        incompatible = parse_args([
            "train_teacher", "--mixup-alpha", "0.2", "--known-only-teacher-data",
            "--alpha-proto", "0.1",
        ])
        with self.assertRaisesRegex(ValueError, "hard-label auxiliaries"):
            validate_teacher_mixup_configuration(incompatible)

    def test_teacher_ema_is_opt_in_and_known_only(self):
        default = parse_args(["train_teacher"])
        validate_teacher_ema_configuration(default)
        valid = parse_args([
            "train_teacher", "--dataset", "cifar100", "--known-only-teacher-data",
            "--teacher-ema-decay", "0.99",
        ])
        validate_teacher_ema_configuration(valid)
        with self.assertRaisesRegex(ValueError, "known-only-teacher-data"):
            validate_teacher_ema_configuration(
                parse_args(["train_teacher", "--teacher-ema-decay", "0.99"])
            )
        with self.assertRaisesRegex(ValueError, r"\[0, 1\)"):
            validate_teacher_ema_configuration(
                parse_args([
                    "train_teacher", "--known-only-teacher-data",
                    "--teacher-ema-decay", "1.0",
                ])
            )

    def test_known_only_teacher_bundle_constructs_no_unknown_or_test_dataset(self):
        class FakeKnownDataset:
            def __init__(self, _root, _known_classes, *, train, include_unknown, **kwargs):
                self.train = train
                self.include_unknown = include_unknown
                self.base = type("Base", (), {"targets": [i % 100 for i in range(1000)]})()
                self.allowed_indices = [
                    index for index, label in enumerate(self.base.targets) if label < 60
                ]

            def __len__(self):
                return len(self.allowed_indices)

        args = parse_args([
            "train_teacher", "--known-only-teacher-data", "--dataset", "cifar100",
            "--split-path", "unused_split.json", "--transform-profile", "cifar",
        ])
        with patch("train.make_class_split", return_value=(list(range(60)), list(range(60, 100))),), \
             patch("train.OpenSetCIFAR100", side_effect=FakeKnownDataset) as dataset_factory:
            bundle = build_known_only_teacher_bundle(args)
        self.assertEqual(len(bundle.train), 540)
        self.assertEqual(len(bundle.val), 60)
        self.assertEqual(dataset_factory.call_count, 2)
        self.assertTrue(all(call.kwargs["train"] for call in dataset_factory.call_args_list))
        self.assertTrue(all(not call.kwargs["include_unknown"] for call in dataset_factory.call_args_list))

    def test_rejection_auxiliary_gradient_projection_removes_conflict(self):
        parameter = torch.nn.Parameter(torch.zeros(2))
        projected, details = project_auxiliary_gradient_against_reference(
            [torch.tensor([1.0, 0.0])],
            [torch.tensor([-1.0, 1.0])],
            [parameter],
        )
        self.assertTrue(details["conflict"])
        self.assertLessEqual(float(torch.dot(projected[0], torch.tensor([1.0, 0.0]))), 1e-6)
        self.assertTrue(torch.allclose(projected[0], torch.tensor([0.0, 1.0])))

    def test_rejection_auxiliary_gradient_projection_preserves_nonconflict(self):
        parameter = torch.nn.Parameter(torch.zeros(2))
        projected, details = project_auxiliary_gradient_against_reference(
            [torch.tensor([1.0, 0.0])],
            [torch.tensor([1.0, 1.0])],
            [parameter],
        )
        self.assertFalse(details["conflict"])
        self.assertTrue(torch.allclose(projected[0], torch.tensor([1.0, 1.0])))

    def test_rejection_auxiliary_gradient_projection_accepts_disabled_objective(self):
        parameter = torch.nn.Parameter(torch.zeros(2))
        projected, details = project_auxiliary_gradient_against_reference(
            [None],
            [None],
            [parameter],
        )
        self.assertFalse(details["conflict"])
        self.assertTrue(torch.equal(projected[0], torch.zeros_like(parameter)))

    def test_rejection_componentwise_projection_routes_terms_before_summing(self):
        parameter = torch.nn.Parameter(torch.zeros(2))
        projected, details = project_auxiliary_gradients_componentwise_against_reference(
            [torch.tensor([1.0, 0.0])],
            {
                "conflicting": [torch.tensor([-1.0, 0.0])],
                "helpful": [torch.tensor([0.0, 1.0])],
            },
            [parameter],
        )
        self.assertTrue(details["conflicting"]["conflict"])
        self.assertFalse(details["helpful"]["conflict"])
        self.assertTrue(torch.allclose(projected[0], torch.tensor([0.0, 1.0])))

    def test_rejection_componentwise_projection_accepts_no_active_terms(self):
        parameter = torch.nn.Parameter(torch.zeros(2))
        projected, details = project_auxiliary_gradients_componentwise_against_reference(
            [torch.tensor([1.0, 0.0])], {}, [parameter]
        )
        self.assertEqual(details, {})
        self.assertTrue(torch.equal(projected[0], torch.zeros_like(parameter)))

    def test_componentwise_rejection_router_cli_mode_is_opt_in(self):
        args = parse_args(
            ["train_student", "--rejection-gradient-conflict-mode", "project_auxiliary_componentwise"]
        )
        self.assertEqual(
            args.rejection_gradient_conflict_mode,
            "project_auxiliary_componentwise",
        )
    def test_relational_distillation_is_disabled_by_default(self):
        args = parse_args(["train_student"])
        self.assertEqual(args.alpha_relational_kd, 0.0)
        self.assertEqual(args.alpha_rejection_relational_kd, 0.0)

    def test_relational_kd_runner_accepts_only_complete_matching_teacher(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            teacher_dir = root_path / "teacher"
            teacher_dir.mkdir()
            split_path = root_path / "split.json"
            split_path.write_text("{}", encoding="utf-8")
            self.assertFalse(complete_teacher_artifacts(teacher_dir, split_path, 2140))

            (teacher_dir / "teacher.pt").write_bytes(b"checkpoint")
            (teacher_dir / "train_teacher_config.json").write_text(
                json.dumps(
                    {
                        "seed": 2140,
                        "split_path": str(split_path),
                        "epochs": 2,
                    }
                ),
                encoding="utf-8",
            )
            (teacher_dir / "train_history.json").write_text(
                json.dumps([{}, {}]), encoding="utf-8"
            )
            self.assertTrue(complete_teacher_artifacts(teacher_dir, split_path, 2140))
            self.assertFalse(complete_teacher_artifacts(teacher_dir, split_path, 2141))

    def test_score_audit_rejector_modes_match_feature_builder(self):
        source = inspect.getsource(build_rejector_features)
        for mode in VALID_REJECTOR_FEATURE_MODES:
            self.assertIn(mode, source)

    def test_score_audit_mc_override_is_documented(self):
        source = inspect.getsource(__import__("scripts.run_score_mode_audit", fromlist=["main"]).main)
        self.assertIn("rejector_mc_samples", source)

    def test_score_audit_support_size_override_is_documented(self):
        source = inspect.getsource(__import__("scripts.run_score_mode_audit", fromlist=["main"]).main)
        self.assertIn("rejector_max_samples", source)

    def test_rejector_support_uses_all_samples_by_default(self):
        args = parse_args(["discover"])
        self.assertEqual(args.rejector_max_samples, 0)
        self.assertFalse(args.rejector_stratified_known)

    def test_nnpu_rejector_api_uses_all_support_by_default(self):
        parameter = inspect.signature(fit_nnpu_feature_rejector).parameters["max_samples"]
        self.assertIsNone(parameter.default)

    def test_all_rejector_api_defaults_use_all_support(self):
        for function in (fit_feature_rejector, fit_pu_feature_rejector):
            with self.subTest(function=function.__name__):
                parameter = inspect.signature(function).parameters["max_samples"]
                self.assertIsNone(parameter.default)

    def test_energy_pu_requires_discovery_pool_and_mixed_pu_protocol(self):
        args = parse_args([
            "train_student", "--alpha-discovery-energy-pu", "0.1",
            "--discovery-pool",
        ])
        needs_discovery, needs_mixed_pu = discovery_training_requirements(args)
        self.assertTrue(needs_discovery)
        self.assertTrue(needs_mixed_pu)

        args.discovery_pool = False
        needs_discovery, needs_mixed_pu = discovery_training_requirements(args)
        self.assertTrue(needs_discovery)
        self.assertTrue(needs_mixed_pu)

    def test_disabled_energy_pu_does_not_require_discovery_pool(self):
        args = parse_args(["train_student"])
        needs_discovery, needs_mixed_pu = discovery_training_requirements(args)
        self.assertFalse(needs_discovery)
        self.assertFalse(needs_mixed_pu)

    def test_every_discovery_objective_requests_discovery_batches(self):
        objectives = [
            ["--alpha-discovery", "0.1"],
            ["--alpha-discovery-feature-consistency", "0.1"],
            ["--alpha-discovery-projection-consistency", "0.1"],
            ["--alpha-discovery-unknown", "0.1"],
            ["--alpha-discovery-energy", "0.1"],
            ["--alpha-discovery-energy-pu", "0.1"],
            ["--alpha-discovery-uniform", "0.1"],
            ["--alpha-discovery-feature-margin", "0.1"],
            ["--alpha-discovery-rejection-feature-margin", "0.1"],
            ["--alpha-discovery-rejection-feature-separation", "0.1"],
            ["--alpha-discovery-uncertainty-feature-margin", "0.1"],
            ["--alpha-discovery-objectosphere", "0.1"],
            ["--alpha-discovery-feature-separation", "0.1"],
            ["--alpha-discovery-boundary", "0.1"],
            ["--alpha-discovery-knn-boundary", "0.1"],
            ["--alpha-discovery-uncertainty-separation", "0.1"],
            ["--alpha-discovery-uncertainty-pu", "0.1"],
            ["--alpha-discovery-rejection-pu-feature-margin", "0.1"],
            ["--alpha-discovery-selective-unknown", "0.1"],
            ["--alpha-discovery-selective-energy", "0.1"],
            ["--alpha-discovery-known-consistency", "0.1"],
            ["--alpha-reciprocal", "0.1", "--reciprocal-points", "2"],
            ["--joint-discovery"],
        ]
        for objective in objectives:
            with self.subTest(objective=objective):
                args = parse_args(["train_student", *objective])
                needs_discovery, _ = discovery_training_requirements(args)
                self.assertTrue(needs_discovery)

    def test_pu_estimators_require_mixed_pool_protocol(self):
        pu_objectives = [
            ["--alpha-discovery-uncertainty-pu", "0.1"],
            ["--alpha-discovery-energy-pu", "0.1"],
            ["--alpha-discovery-rejection-pu-feature-margin", "0.1"],
            ["--alpha-discovery-boundary", "0.1", "--discovery-boundary-mode", "pu"],
            [
                "--alpha-discovery-uncertainty-feature-margin", "0.1",
                "--discovery-uncertainty-feature-margin-mode", "pu_corrected",
            ],
        ]
        for objective in pu_objectives:
            with self.subTest(objective=objective):
                args = parse_args(["train_student", *objective])
                needs_discovery, needs_mixed_pu = discovery_training_requirements(args)
                self.assertTrue(needs_discovery)
                self.assertTrue(needs_mixed_pu)

    def test_encoder_layerwise_lr_decay_preserves_default_and_orders_stages(self):
        model = build_model(3, backbone="resnet18", pretrained=False)
        base_lr = 0.01
        default_groups = build_encoder_optimizer_groups(model.encoder, base_lr, 1.0)
        self.assertEqual(len(default_groups), 1)
        self.assertAlmostEqual(default_groups[0]["lr"], base_lr)

        groups = build_encoder_optimizer_groups(model.encoder, base_lr, 0.5)
        self.assertGreater(len(groups), 1)
        learning_rates = [group["lr"] for group in groups]
        self.assertEqual(learning_rates, sorted(learning_rates, reverse=True))
        self.assertAlmostEqual(max(learning_rates), base_lr)
        self.assertAlmostEqual(min(learning_rates), base_lr * (0.5 ** 7))

    def test_encoder_layerwise_lr_decay_rejects_invalid_values(self):
        model = build_model(3, backbone="resnet18", pretrained=False)
        with self.assertRaises(ValueError):
            build_encoder_optimizer_groups(model.encoder, 0.01, 0.0)
        with self.assertRaises(ValueError):
            build_encoder_optimizer_groups(model.encoder, 0.01, 1.1)

    def test_score_distribution_overlap_reports_separation_and_threshold(self):
        score = np.array([0.1, 0.2, 0.3, 1.2, 1.4, 1.6], dtype=float)
        known_mask = np.array([True, True, True, False, False, False])
        report = score_distribution_overlap(score, known_mask, threshold=0.5)
        self.assertEqual(report["known"]["count"], 3)
        self.assertEqual(report["unknown"]["count"], 3)
        self.assertGreater(report["mean_gap_unknown_minus_known"], 0.0)
        self.assertGreater(report["ks_distance"], 0.0)
        self.assertEqual(report["known_above_threshold"], 0.0)
        self.assertEqual(report["unknown_above_threshold"], 1.0)

    def test_rejection_branch_has_separate_outputs_and_gradients(self):
        model = build_model(
            3,
            backbone="resnet18",
            pretrained=False,
            rejection_feature_dim=16,
        )
        outputs = model(torch.randn(4, 3, 32, 32))
        self.assertEqual(tuple(outputs["logits"].shape), (4, 3))
        self.assertEqual(tuple(outputs["rejection_input"].shape), (4, 512))
        self.assertEqual(tuple(outputs["rejection_features"].shape), (4, 16))
        self.assertEqual(tuple(outputs["rejection_logits"].shape), (4, 3))
        loss = outputs["rejection_logits"].mean() + outputs["uncertainty"].mean()
        loss.backward()
        self.assertIsNotNone(model.rejection_projector[0].weight.grad)
        self.assertIsNotNone(model.encoder.features[0].weight.grad)
        self.assertIsNone(model.classifier.weight.grad)

    def test_independent_rejection_encoder_has_task_specific_gradient_path(self):
        torch.manual_seed(19)
        model = build_model(
            3,
            backbone="resnet18",
            pretrained=False,
            rejection_feature_dim=16,
            independent_rejection_encoder=True,
        )
        images = torch.randn(4, 3, 32, 32)
        outputs = model(images)
        self.assertEqual(tuple(outputs["features"].shape), (4, 512))
        self.assertEqual(tuple(outputs["rejection_input"].shape), (4, 512))
        self.assertEqual(tuple(outputs["rejection_features"].shape), (4, 16))
        self.assertIsNotNone(model.rejection_encoder)

        outputs["rejection_logits"].sum().backward()
        self.assertIsNotNone(model.rejection_encoder.features[0].weight.grad)
        self.assertIsNotNone(model.rejection_projector[0].weight.grad)
        self.assertIsNone(model.encoder.features[0].weight.grad)
        self.assertIsNone(model.classifier.weight.grad)

        model.zero_grad(set_to_none=True)
        outputs = model(images)
        outputs["logits"].sum().backward()
        self.assertIsNotNone(model.encoder.features[0].weight.grad)
        self.assertIsNone(model.rejection_encoder.features[0].weight.grad)

    def test_independent_rejection_encoder_preserves_paired_head_initialization(self):
        torch.manual_seed(23)
        control = build_model(3, pretrained=False, rejection_feature_dim=8)
        torch.manual_seed(23)
        treatment = build_model(
            3,
            pretrained=False,
            rejection_feature_dim=8,
            independent_rejection_encoder=True,
        )
        for name in (
            "classifier",
            "rejection_projector",
            "rejection_classifier",
            "rejection_uncertainty_head",
        ):
            control_parameters = dict(getattr(control, name).named_parameters())
            treatment_parameters = dict(getattr(treatment, name).named_parameters())
            self.assertEqual(control_parameters.keys(), treatment_parameters.keys())
            for parameter_name in control_parameters:
                self.assertTrue(
                    torch.equal(
                        control_parameters[parameter_name],
                        treatment_parameters[parameter_name],
                    ),
                    msg=f"seeded initialization differs for {name}.{parameter_name}",
                )

    def test_independent_rejection_encoder_requires_rejection_head(self):
        with self.assertRaisesRegex(ValueError, "rejection_feature_dim"):
            build_model(
                3,
                backbone="resnet18",
                pretrained=False,
                independent_rejection_encoder=True,
            )

    def test_independent_rejection_input_layernorm_is_explicit_and_applied(self):
        model = build_model(
            3,
            pretrained=False,
            rejection_feature_dim=8,
            independent_rejection_encoder=True,
            independent_rejection_input_norm="layernorm",
        )
        outputs = model(torch.randn(4, 3, 32, 32))
        self.assertEqual(model.independent_rejection_input_norm, "layernorm")
        self.assertFalse(torch.allclose(outputs["rejection_raw_input"], outputs["rejection_input"]))
        self.assertTrue(
            torch.allclose(
                outputs["rejection_input"].mean(dim=1),
                torch.zeros(4),
                atol=1e-5,
            )
        )

    def test_independent_rejection_input_norm_requires_independent_encoder(self):
        with self.assertRaisesRegex(ValueError, "requires an independent rejection encoder"):
            build_model(
                3,
                pretrained=False,
                rejection_feature_dim=8,
                independent_rejection_input_norm="layernorm",
            )

    def test_independent_rejection_encoder_can_copy_shared_backbone_initialization(self):
        torch.manual_seed(31)
        model = build_model(
            3,
            pretrained=False,
            rejection_feature_dim=8,
            independent_rejection_encoder=True,
            independent_rejection_encoder_init="shared_backbone",
        )
        shared = dict(model.encoder.named_parameters())
        independent = dict(model.rejection_encoder.named_parameters())
        self.assertEqual(shared.keys(), independent.keys())
        for name in shared:
            self.assertTrue(torch.equal(shared[name], independent[name]), name)
            self.assertIsNot(shared[name], independent[name])

        outputs = model(torch.randn(2, 3, 32, 32))
        outputs["rejection_logits"].sum().backward()
        self.assertIsNotNone(model.rejection_encoder.features[0].weight.grad)
        self.assertIsNone(model.encoder.features[0].weight.grad)

    def test_independent_rejection_encoder_default_is_shared_backbone(self):
        model = build_model(
            3,
            pretrained=False,
            rejection_feature_dim=8,
            independent_rejection_encoder=True,
        )
        self.assertEqual(model.independent_rejection_encoder_init, "shared_backbone")
        self.assertEqual(type(model.rejection_encoder), type(model.encoder))

    def test_representation_audit_script_wires_independent_encoder_options(self):
        source = Path(PROJECT_ROOT / "scripts" / "audit_rejection_representation.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("independent_rejection_encoder=bool(independent_rejection_encoder)", source)
        self.assertIn("independent_rejection_encoder_init=independent_rejection_encoder_init", source)
        self.assertIn("case.get(\"independent_rejection_encoder\"", source)
        self.assertIn("evaluation_split", source)
        self.assertIn("comparison_split", source)
        self.assertIn("_cross_split_multiclass_probe_accuracy", source)
        self.assertIn("_feature_statistics", source)
        self.assertIn("independent_rejection_input_norm", source)

    def test_random_backbone_init_is_same_architecture_and_rng_isolated(self):
        torch.manual_seed(37)
        copied = build_model(
            3,
            backbone="resnet18",
            pretrained=False,
            rejection_feature_dim=8,
            independent_rejection_encoder=True,
            independent_rejection_encoder_init="shared_backbone",
        )
        torch.manual_seed(37)
        randomized = build_model(
            3,
            backbone="resnet18",
            pretrained=False,
            rejection_feature_dim=8,
            independent_rejection_encoder=True,
            independent_rejection_encoder_init="random_backbone",
        )

        copied_state = copied.rejection_encoder.state_dict()
        random_state = randomized.rejection_encoder.state_dict()
        self.assertEqual(copied_state.keys(), random_state.keys())
        self.assertEqual(
            {key: value.shape for key, value in copied_state.items()},
            {key: value.shape for key, value in random_state.items()},
        )
        self.assertEqual(
            sum(p.numel() for p in copied.rejection_encoder.parameters()),
            sum(p.numel() for p in randomized.rejection_encoder.parameters()),
        )
        self.assertTrue(
            any(
                not torch.equal(copied_state[key], random_state[key])
                for key in copied_state
                if copied_state[key].is_floating_point()
            )
        )

        # The optional encoder must not shift initialization of any other head.
        for name in (
            "encoder",
            "classifier",
            "rejection_projector",
            "rejection_classifier",
            "rejection_uncertainty_head",
            "uncertainty_head",
            "projector",
        ):
            left = dict(getattr(copied, name).state_dict())
            right = dict(getattr(randomized, name).state_dict())
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assertTrue(torch.equal(left[key], right[key]), f"{name}.{key}")

    def test_independent_rejection_encoder_pu_detach_updates_only_rejection_heads(self):
        model = build_model(
            3,
            backbone="resnet18",
            pretrained=False,
            rejection_feature_dim=8,
            independent_rejection_encoder=True,
        )
        images = torch.randn(2, 3, 32, 32)
        known_output = model(images)
        unlabeled_output = model(images + 0.1)
        known_u, unlabeled_u = uncertainty_pu_predictions(
            model, known_output, (unlabeled_output,), detach_features=True
        )
        nnpu_known_uncertainty_loss(known_u, unlabeled_u, known_prior=0.5).backward()
        self.assertIsNone(model.rejection_encoder.features[0].weight.grad)
        self.assertIsNotNone(model.rejection_uncertainty_head[0].weight.grad)
        self.assertIsNone(model.encoder.features[0].weight.grad)

    def test_independent_rejection_encoder_vos_features_do_not_train_rejector(self):
        from novel_discovery.pipeline import pseudo_forward_from_features

        model = build_model(
            3,
            backbone="resnet18",
            pretrained=False,
            rejection_feature_dim=8,
            independent_rejection_encoder=True,
        )
        logits, uncertainty = pseudo_forward_from_features(
            model, torch.randn(2, 512), stochastic=False
        )
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertTrue(torch.equal(uncertainty, torch.zeros_like(uncertainty)))

    def test_rejection_decorrelation_penalty_detects_cross_branch_dependence(self):
        generator = torch.Generator().manual_seed(7)
        shared = torch.randn(64, 4, generator=generator)
        correlated = torch.cat(
            [shared[:, :2] + 0.01 * torch.randn(64, 2, generator=generator),
             torch.randn(64, 1, generator=generator)], dim=1
        ).requires_grad_(True)
        independent = torch.randn(64, 3, generator=generator).requires_grad_(True)
        correlated_loss = feature_cross_covariance_loss(shared, correlated)
        independent_loss = feature_cross_covariance_loss(shared, independent)
        self.assertGreater(float(correlated_loss), float(independent_loss))
        correlated_loss.backward()
        self.assertIsNotNone(correlated.grad)
        self.assertTrue(torch.isfinite(correlated.grad).all())

    def test_rejection_decorrelation_argument_is_disabled_by_default(self):
        args = parse_args(["train_student", "--dataset", "toy"])
        self.assertEqual(args.alpha_rejection_decorrelation, 0.0)

    def test_teacher_rejection_feature_dimension_can_be_fixed_across_kd_arms(self):
        defaults = parse_args(["train_student", "--dataset", "toy"])
        explicit = parse_args(
            [
                "train_student",
                "--dataset",
                "toy",
                "--rejection-feature-dim",
                "128",
                "--teacher-rejection-feature-dim",
                "128",
            ]
        )
        self.assertEqual(defaults.teacher_rejection_feature_dim, 0)
        self.assertEqual(explicit.teacher_rejection_feature_dim, 128)

    def test_rejection_embedding_mode_uses_independent_features(self):
        outputs = {
            "features": np.zeros((2, 4), dtype=np.float32),
            "rejection_features": np.asarray(
                [[3.0, 0.0], [0.0, 4.0]], dtype=np.float32
            ),
        }
        result = build_rejector_features(outputs, feature_mode="rejection_embedding")
        np.testing.assert_allclose(
            result, np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        )

    def test_rejection_outlier_uniform_option_is_exposed(self):
        args = parse_args(
            [
                "train_student",
                "--dataset",
                "toy",
                "--alpha-outlier-rejection-uniform",
                "0.05",
            ]
        )
        self.assertAlmostEqual(args.alpha_outlier_rejection_uniform, 0.05)

    def test_model_seed_is_independent_from_data_split_seed(self):
        defaults = parse_args(["train_student", "--seed", "42"])
        seeded = parse_args(
            ["train_student", "--seed", "42", "--model-seed", "43"]
        )
        self.assertEqual(defaults.seed, 42)
        self.assertIsNone(defaults.model_seed)
        self.assertEqual(seeded.seed, 42)
        self.assertEqual(seeded.model_seed, 43)

    def test_rejection_uncertainty_augmented_mode_keeps_rejection_base(self):
        outputs = {
            "features": np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            "rejection_features": np.asarray(
                [[3.0, 0.0], [0.0, 4.0]], dtype=np.float32
            ),
            "logits": np.zeros((2, 2), dtype=np.float32),
            "probs": np.full((2, 2), 0.5, dtype=np.float32),
            "entropy": np.zeros(2, dtype=np.float32),
            "head_uncertainty": np.zeros(2, dtype=np.float32),
            "epistemic": np.zeros(2, dtype=np.float32),
            "expected_entropy": np.zeros(2, dtype=np.float32),
            "aleatoric": np.zeros(2, dtype=np.float32),
        }
        result = build_rejector_features(
            outputs, feature_mode="rejection_uncertainty_augmented"
        )
        self.assertEqual(result.shape, (2, 2 + 2 + 4 + 3))
        np.testing.assert_allclose(result[:, :2], np.eye(2, dtype=np.float32))

    def test_rejection_logit_augmented_mode_uses_rejection_logits(self):
        outputs = {
            "features": np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            "rejection_features": np.asarray(
                [[3.0, 0.0], [0.0, 4.0]], dtype=np.float32
            ),
            "logits": np.zeros((2, 2), dtype=np.float32),
            "probs": np.full((2, 2), 0.5, dtype=np.float32),
            "entropy": np.zeros(2, dtype=np.float32),
            "head_uncertainty": np.zeros(2, dtype=np.float32),
            "rejection_logits": np.asarray(
                [[2.0, 0.0], [0.0, 2.0]], dtype=np.float32
            ),
        }
        result = build_rejector_features(
            outputs, feature_mode="rejection_logit_augmented"
        )
        # rejection base (2) + classifier summary (2+1+1+1+1) +
        # rejection logits and their entropy/max-probability/margin (2+3).
        self.assertEqual(result.shape, (2, 2 + 6 + 5))
        np.testing.assert_allclose(result[:, :2], np.eye(2, dtype=np.float32))
        np.testing.assert_allclose(result[:, 2 + 6 : 2 + 6 + 2], outputs["rejection_logits"])
        self.assertAlmostEqual(float(result[0, -1]), float(result[1, -1]), places=6)

    def test_rejection_support_logit_mode_requires_support_score(self):
        outputs = {
            "features": np.zeros((1, 2), dtype=np.float32),
            "rejection_features": np.ones((1, 2), dtype=np.float32),
            "logits": np.zeros((1, 2), dtype=np.float32),
            "probs": np.full((1, 2), 0.5, dtype=np.float32),
            "entropy": np.zeros(1, dtype=np.float32),
            "head_uncertainty": np.zeros(1, dtype=np.float32),
            "rejection_logits": np.zeros((1, 2), dtype=np.float32),
        }
        with self.assertRaisesRegex(ValueError, "known_support_score"):
            build_rejector_features(
                outputs, feature_mode="rejection_support_logit_augmented"
            )

    def test_rejection_support_modes_share_the_same_base_and_support_feature(self):
        outputs = {
            "features": np.asarray([[1.0, 0.0]], dtype=np.float32),
            "rejection_features": np.asarray([[0.0, 2.0]], dtype=np.float32),
            "logits": np.asarray([[1.0, 0.0]], dtype=np.float32),
            "probs": np.asarray([[0.75, 0.25]], dtype=np.float32),
            "entropy": np.asarray([0.5], dtype=np.float32),
            "head_uncertainty": np.asarray([0.1], dtype=np.float32),
            "rejection_logits": np.asarray([[2.0, 0.0]], dtype=np.float32),
            "known_support_score": np.asarray([0.3], dtype=np.float32),
        }
        base = build_rejector_features(
            outputs, feature_mode="rejection_support_augmented"
        )
        with_logits = build_rejector_features(
            outputs, feature_mode="rejection_support_logit_augmented"
        )
        np.testing.assert_allclose(base[:, :8], with_logits[:, :8])
        self.assertEqual(base.shape[1], 2 + 2 + 4 + 1)
        self.assertEqual(with_logits.shape[1], base.shape[1] + 2 + 3)
        self.assertAlmostEqual(float(base[0, -1]), 0.3)
        self.assertAlmostEqual(float(with_logits[0, -1]), 0.3)

    def test_predicted_support_mode_appends_class_conditioned_support_feature(self):
        outputs = {
            "features": np.asarray([[1.0, 0.0]], dtype=np.float32),
            "logits": np.asarray([[1.0, 0.0]], dtype=np.float32),
            "probs": np.asarray([[0.75, 0.25]], dtype=np.float32),
            "entropy": np.asarray([0.5], dtype=np.float32),
            "head_uncertainty": np.asarray([0.1], dtype=np.float32),
            "known_support_score": np.asarray([0.3], dtype=np.float32),
            "predicted_support_score": np.asarray([0.7], dtype=np.float32),
        }
        result = build_rejector_features(
            outputs, feature_mode="predicted_support_augmented"
        )
        self.assertEqual(result.shape[1], 2 + 2 + 4 + 1 + 1)
        self.assertAlmostEqual(float(result[0, -2]), 0.3)
        self.assertAlmostEqual(float(result[0, -1]), 0.7)

    def test_rejection_balanced_support_mode_normalizes_class_logit_block(self):
        outputs = {
            "features": np.asarray([[1.0, 0.0]], dtype=np.float32),
            "rejection_features": np.asarray([[0.0, 2.0]], dtype=np.float32),
            "logits": np.asarray([[3.0, 4.0]], dtype=np.float32),
            "probs": np.asarray([[0.75, 0.25]], dtype=np.float32),
            "entropy": np.asarray([0.5], dtype=np.float32),
            "head_uncertainty": np.asarray([0.1], dtype=np.float32),
            "known_support_score": np.asarray([0.3], dtype=np.float32),
        }
        result = build_rejector_features(
            outputs, feature_mode="rejection_balanced_support_augmented"
        )
        np.testing.assert_allclose(result[0, 2:4], [0.6, 0.8], atol=1e-6)

    def test_rejection_logit_mode_requires_extracted_logits(self):
        outputs = {
            "features": np.zeros((1, 2), dtype=np.float32),
            "rejection_features": np.ones((1, 2), dtype=np.float32),
            "logits": np.zeros((1, 2), dtype=np.float32),
            "probs": np.full((1, 2), 0.5, dtype=np.float32),
            "entropy": np.zeros(1, dtype=np.float32),
            "head_uncertainty": np.zeros(1, dtype=np.float32),
        }
        with self.assertRaisesRegex(ValueError, "rejection_logits"):
            build_rejector_features(outputs, feature_mode="rejection_logit_augmented")

    def test_parser_accepts_rejection_logit_modes(self):
        for mode in (
            "rejection_support_augmented",
            "rejection_balanced_support_augmented",
            "rejection_logit_augmented",
            "rejection_support_logit_augmented",
            "predicted_support_augmented",
        ):
            args = parse_args(
                ["discover", "--dataset", "toy", "--rejector-feature-mode", mode]
            )
            self.assertEqual(args.rejector_feature_mode, mode)

    def test_parser_accepts_boundary_consensus_candidate_space(self):
        args = parse_args(
            [
                "train_student",
                "--dataset",
                "toy",
                "--discovery-feature-candidate-gating",
                "--discovery-feature-candidate-space",
                "shared_boundary_consensus",
            ]
        )
        self.assertEqual(args.discovery_feature_candidate_space, "shared_boundary_consensus")

    def test_soft_boundary_consensus_uses_bounded_risk_weights(self):
        logits = torch.tensor([[4.0, 0.0], [0.0, 0.0], [-1.0, 1.0]])
        uncertainty = torch.tensor([0.0, 0.5, 1.0])
        weights = compute_discovery_consensus_weights(logits, uncertainty)
        self.assertEqual(tuple(weights.shape), (3,))
        self.assertTrue(torch.all(weights >= 0.25))
        self.assertTrue(torch.all(weights <= 1.0))
        self.assertGreater(float(weights[1]), float(weights[0]))

    def test_nondefault_rejector_features_cannot_be_silently_ignored(self):
        args = parse_args(
            [
                "discover",
                "--dataset",
                "toy",
                "--rejector-feature-mode",
                "rejection_balanced_support_augmented",
            ]
        )
        with self.assertRaisesRegex(ValueError, "only affects the final detector"):
            validate_rejector_configuration(args)

    def test_strict_mixed_rejector_rejects_hard_unknown_labels(self):
        args = parse_args(
            [
                "discover",
                "--dataset", "toy",
                "--discovery-pool-mode", "mixed",
                "--rejector-strict-mixed",
                "--score-mode", "feature_rejector",
                "--rejector-training", "hard",
            ]
        )
        with self.assertRaisesRegex(ValueError, "hard.*known samples"):
            validate_rejector_configuration(args)

    def test_mixed_rejector_rejects_hard_labels_for_entire_pool(self):
        args = parse_args(
            [
                "discover",
                "--dataset", "toy",
                "--discovery-pool-mode", "mixed",
                "--score-mode", "feature_rejector",
                "--rejector-training", "hard",
            ]
        )
        with self.assertRaisesRegex(ValueError, "unlabeled mixed pool"):
            validate_rejector_configuration(args)

    def test_mixed_rejector_allows_explicit_pseudo_unknown_selection(self):
        args = parse_args(
            [
                "discover",
                "--dataset", "toy",
                "--discovery-pool-mode", "mixed",
                "--score-mode", "feature_rejector",
                "--rejector-training", "hard",
                "--rejector-pool-selection", "high_risk",
            ]
        )
        validate_rejector_configuration(args)

    def test_rejector_protocol_metadata_distinguishes_supervision_semantics(self):
        pure = parse_args(
            [
                "discover", "--dataset", "toy",
                "--discovery-pool-mode", "unknown",
                "--score-mode", "feature_rejector",
                "--rejector-training", "hard",
            ]
        )
        mixed = parse_args(
            [
                "discover", "--dataset", "toy",
                "--discovery-pool-mode", "mixed",
                "--score-mode", "feature_rejector",
                "--rejector-training", "nnpu",
            ]
        )
        pseudo = parse_args(
            [
                "discover", "--dataset", "toy",
                "--discovery-pool-mode", "mixed",
                "--score-mode", "feature_rejector",
                "--rejector-training", "hard",
                "--rejector-pool-selection", "high_risk",
            ]
        )
        self.assertEqual(
            rejector_protocol_metadata(pure)["interpretation"],
            "pure_unknown_hard_control",
        )
        self.assertEqual(
            rejector_protocol_metadata(mixed)["interpretation"],
            "unlabeled_mixed_pu",
        )
        self.assertEqual(
            rejector_protocol_metadata(pseudo)["interpretation"],
            "model_selected_pseudo_unknown",
        )

    def test_effective_score_protocol_records_inactive_fusion_configuration(self):
        args = parse_args(
            [
                "discover",
                "--dataset", "toy",
                "--score-mode", "feature_rejector",
                "--fusion-base-score", "normalized_entropy_min_class_knn",
            ]
        )
        metadata = effective_score_protocol_metadata(
            args,
            selected_score_mode="feature_rejector",
            threshold_policy_report={"type": "known_val_known_coverage"},
            calibration_dataset_source="known_validation",
        )
        self.assertTrue(metadata["feature_rejector_active"])
        self.assertTrue(metadata["feature_rejector_score_active"])
        self.assertFalse(metadata["fusion_active"])
        self.assertFalse(metadata["fusion_base_score_active"])
        self.assertFalse(metadata["knn_ood_enabled"])
        self.assertEqual(metadata["knn_support_bank_source"], "not_constructed")
        self.assertEqual(metadata["threshold_source"], "known_validation")
        self.assertFalse(metadata["test_labels_used_for_training_or_calibration"])

    def test_effective_score_protocol_rejects_inactive_knn_fusion_dependency(self):
        args = parse_args(
            [
                "discover",
                "--dataset", "toy",
                "--score-mode", "feature_rejector_fusion",
                "--fusion-base-score", "normalized_entropy_min_class_knn",
            ]
        )
        with self.assertRaisesRegex(ValueError, "requires --knn-ood"):
            validate_effective_score_configuration(args, "feature_rejector_fusion")

    def test_effective_score_protocol_records_knn_bank_source_and_size(self):
        args = parse_args(
            [
                "discover",
                "--dataset", "toy",
                "--score-mode", "feature_rejector_fusion",
                "--fusion-base-score", "normalized_entropy_min_class_knn",
                "--knn-ood",
            ]
        )
        bank = {"features": np.zeros((7, 3), dtype=np.float32)}
        metadata = effective_score_protocol_metadata(
            args,
            selected_score_mode="feature_rejector_fusion",
            knn_bank=bank,
            threshold_policy_report={"type": "known_val_known_coverage"},
            calibration_dataset_source="independent_calibration_subset",
        )
        validate_effective_score_configuration(args, "feature_rejector_fusion")
        self.assertTrue(metadata["fusion_active"])
        self.assertTrue(metadata["fusion_base_score_active"])
        self.assertEqual(
            metadata["knn_support_bank_source"],
            "known_supervised_training_features",
        )
        self.assertEqual(metadata["knn_support_bank_size"], 7)
        self.assertEqual(
            metadata["threshold_calibration_dataset"],
            "independent_calibration_subset",
        )

    def test_prototype_augmented_rejector_features_append_classwise_similarity(self):
        outputs = {
            "features": np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            "logits": np.zeros((2, 2), dtype=np.float32),
            "probs": np.full((2, 2), 0.5, dtype=np.float32),
            "entropy": np.zeros(2, dtype=np.float32),
            "head_uncertainty": np.zeros(2, dtype=np.float32),
            "prototype_similarity": np.asarray(
                [[1.0, 0.0], [0.0, 1.0]], dtype=np.float32
            ),
        }
        result = build_rejector_features(outputs, feature_mode="prototype_augmented")
        self.assertEqual(result.shape, (2, 2 + 2 + 4 + 2))
        np.testing.assert_allclose(result[:, -2:], outputs["prototype_similarity"])

    def test_checkpoint_rejects_mismatched_class_split(self):
        with tempfile.TemporaryDirectory() as root:
            model = build_model(2, backbone="resnet18", pretrained=False)
            path = Path(root, "model.pt")
            save_checkpoint(
                model,
                path,
                extra={"known_classes": [4, 9], "novel_classes": [1, 2, 3]},
            )
            with self.assertRaisesRegex(ValueError, "known_classes"):
                load_checkpoint(
                    build_model(2, backbone="resnet18", pretrained=False),
                    path,
                    torch.device("cpu"),
                    expected_known_classes=[0, 1],
                    expected_novel_classes=[2, 3, 4],
                )

    def test_command_configs_survive_legacy_config_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            save_command_config(root, "train_student", {"command": "train_student", "epochs": 3})
            save_command_config(root, "discover", {"command": "discover", "score_mode": "energy"})
            train_config = Path(root, "train_student_config.json")
            discover_config = Path(root, "discover_config.json")
            legacy_config = Path(root, "config.json")
            self.assertEqual(json.loads(train_config.read_text(encoding="utf-8"))["epochs"], 3)
            self.assertEqual(json.loads(discover_config.read_text(encoding="utf-8"))["score_mode"], "energy")
            self.assertEqual(json.loads(legacy_config.read_text(encoding="utf-8"))["command"], "discover")

    def test_teacher_is_valid_discovery_selection_model(self):
        args = parse_args(
            [
                "train_student",
                "--dataset",
                "toy",
                "--discovery-selection-model",
                "teacher",
            ]
        )
        self.assertEqual(args.discovery_selection_model, "teacher")

    def test_teacher_can_supply_frozen_feature_margin_weights(self):
        args = parse_args(
            [
                "train_student",
                "--dataset",
                "toy",
                "--discovery-selection-model",
                "teacher",
                "--discovery-feature-margin-weight-source",
                "ema_product",
            ]
        )
        self.assertEqual(args.discovery_selection_model, "teacher")
        self.assertEqual(args.discovery_feature_margin_weight_source, "ema_product")

    def test_joint_prototype_refresh_is_opt_in(self):
        args = parse_args(["train_student", "--dataset", "toy"])
        self.assertEqual(args.joint_prototype_refresh_epochs, 0)
        args = parse_args(
            [
                "train_student",
                "--dataset",
                "toy",
                "--joint-prototype-refresh-epochs",
                "2",
            ]
        )
        self.assertEqual(args.joint_prototype_refresh_epochs, 2)

    def test_feature_overlap_diagnostics_separate_easy_known_and_unknown(self):
        known = np.asarray([[1.0, 0.0], [0.9, 0.1]], dtype=np.float32)
        unknown = np.asarray([[-1.0, 0.0], [-0.9, -0.1]], dtype=np.float32)
        result = _distribution_summary(1.0 - known[:, 0], 1.0 - unknown[:, 0])
        self.assertGreater(result["unknownness_auroc"], 0.99)
        self.assertLess(result["histogram_overlap_0_to_1"], 0.5)

    def test_discovery_detail_keeps_feature_norm_when_available(self):
        detail = {"score": np.asarray([1.0, 2.0]), "feature_norm": np.asarray([3.0, 4.0])}
        self.assertEqual(detail["feature_norm"].tolist(), [3.0, 4.0])

    def test_empirical_centroid_builder_skips_unobserved_classes(self):
        features = np.asarray([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]], dtype=np.float32)
        labels = np.asarray([0, 0, 2])
        centers, classes = _class_centroids(features, labels, num_classes=4)
        self.assertEqual(classes, [0, 2])
        self.assertEqual(centers.shape, (2, 2))
        np.testing.assert_allclose(np.linalg.norm(centers, axis=1), 1.0, atol=1e-6)

    def test_unknown_feature_boundary_loss_is_finite_and_differentiable(self):
        known = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], requires_grad=False)
        labels = torch.tensor([0, 0, 1])
        unknown = torch.tensor([[0.8, 0.2], [-0.2, 0.9]], requires_grad=True)
        prototypes = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=False)
        loss = unknown_feature_boundary_loss(
            known, labels, unknown, prototypes, similarity_margin=0.2
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(unknown.grad)
        self.assertTrue(torch.isfinite(unknown.grad).all())

    def test_pu_unknown_feature_boundary_corrects_known_contamination(self):
        known = torch.tensor(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], requires_grad=False
        )
        labels = torch.tensor([0, 0, 1])
        mixed = torch.tensor(
            [[1.0, 0.0], [-1.0, 0.0]], requires_grad=True
        )
        prototypes = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        loss = pu_unknown_feature_boundary_loss(
            known,
            labels,
            mixed,
            prototypes,
            known_prior=0.5,
            similarity_margin=0.2,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss), 0.0)
        loss.backward()
        self.assertIsNotNone(mixed.grad)
        self.assertTrue(torch.isfinite(mixed.grad).all())

    def test_selection_conditional_boundary_uses_selected_known_reference(self):
        prototypes = torch.tensor([[1.0, 0.0]])
        known = torch.tensor(
            [[0.8, 0.6], [0.2, (1.0 - 0.2**2) ** 0.5]]
        )
        labels = torch.tensor([0, 0])
        selected_known = known[:1]
        selected_mixed = torch.tensor(
            [[0.8, 0.6], [0.4, (1.0 - 0.4**2) ** 0.5]],
            requires_grad=True,
        )
        selected_prior = float(selection_conditional_known_prior(0.2, 0.5, 0.2))

        corrected = pu_unknown_feature_boundary_loss(
            selected_known,
            labels[:1],
            selected_mixed,
            prototypes,
            known_prior=selected_prior,
            similarity_margin=0.0,
            prototype_weight=1.0,
        )
        mismatched_reference = pu_unknown_feature_boundary_loss(
            known,
            labels,
            selected_mixed,
            prototypes,
            known_prior=selected_prior,
            similarity_margin=0.0,
            prototype_weight=1.0,
        )

        self.assertAlmostEqual(float(corrected.detach()), 0.4, places=5)
        self.assertAlmostEqual(float(mismatched_reference.detach()), 0.7, places=5)
        corrected.backward()
        self.assertIsNotNone(selected_mixed.grad)
        self.assertTrue(torch.isfinite(selected_mixed.grad).all())

    def test_soft_unknown_feature_separation_accepts_sample_weights(self):
        known = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        unknown = torch.tensor([[0.8, 0.2], [-0.2, 0.9]], requires_grad=True)
        weights = torch.tensor([1.0, 0.5])
        loss = unknown_feature_separation_loss(
            known,
            unknown,
            similarity_margin=0.0,
            temperature=0.1,
            sample_weight=weights,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.detach().item(), 0.0)
        loss.backward()
        self.assertIsNotNone(unknown.grad)
        self.assertTrue(torch.isfinite(unknown.grad).all())

    def test_knn_support_boundary_loss_pushes_samples_outside_known_support(self):
        bank = [
            torch.tensor([[1.0, 0.0], [0.99, 0.1]]),
            torch.tensor([[0.0, 1.0], [0.1, 0.99]]),
            torch.empty(0, 0),
        ]
        radii = torch.tensor([0.1, 0.1, 0.0])
        near = torch.tensor([[1.0, 0.0]], requires_grad=True)
        far = torch.tensor([[-1.0, -1.0]], requires_grad=True)
        near_loss = knn_support_boundary_loss(near, bank, radii, k=2, margin=0.05)
        far_loss = knn_support_boundary_loss(far, bank, radii, k=2, margin=0.05)
        self.assertGreater(float(near_loss), float(far_loss))
        self.assertEqual(float(far_loss), 0.0)
        near_loss.backward()
        self.assertIsNotNone(near.grad)
        self.assertTrue(torch.isfinite(near.grad).all())

    def test_knn_support_boundary_loss_accepts_continuous_sample_weights(self):
        bank = [torch.tensor([[1.0, 0.0], [0.98, 0.02]])]
        radii = torch.tensor([0.2])
        features = torch.tensor([[1.0, 0.0], [0.98, 0.02]], requires_grad=True)
        weights = torch.tensor([1.0, 0.0])
        loss = knn_support_boundary_loss(
            features,
            bank,
            radii,
            k=2,
            margin=0.05,
            sample_weights=weights,
        )
        self.assertGreater(loss.detach().item(), 0.0)
        loss.backward()
        self.assertIsNotNone(features.grad)

    def test_knn_support_boundary_smoothmax_is_finite_and_not_default(self):
        bank = [
            torch.tensor([[1.0, 0.0], [0.98, 0.2]]),
            torch.tensor([[0.0, 1.0], [0.2, 0.98]]),
        ]
        radii = torch.tensor([0.1, 0.1])
        query = torch.tensor([[0.95, 0.25]], requires_grad=True)
        hard = knn_support_boundary_loss(query, bank, radii, k=1, margin=0.05)
        smooth = knn_support_boundary_loss(
            query,
            bank,
            radii,
            k=1,
            margin=0.05,
            aggregation="smoothmax",
            temperature=0.1,
        )
        self.assertTrue(torch.isfinite(smooth))
        self.assertGreaterEqual(float(smooth), 0.0)
        self.assertNotAlmostEqual(float(hard), float(smooth), places=7)
        smooth.backward()
        self.assertIsNotNone(query.grad)

    def test_pu_knn_support_boundary_corrects_known_reference(self):
        bank = [torch.tensor([[1.0, 0.0], [0.99, 0.1]])]
        radii = torch.tensor([0.2])
        known = torch.tensor([[1.0, 0.0], [0.99, 0.1]])
        mixed = torch.tensor(
            [[1.0, 0.0], [-1.0, 0.0]], requires_grad=True
        )
        pure = knn_support_boundary_loss(
            mixed, bank, radii, k=2, margin=0.05
        )
        corrected = pu_knn_support_boundary_loss(
            mixed,
            bank,
            radii,
            k=2,
            margin=0.05,
            known_features=known,
            known_prior=0.5,
        )
        self.assertLess(float(corrected), float(pure))
        self.assertTrue(torch.isfinite(corrected))
        corrected.backward()
        self.assertIsNotNone(mixed.grad)
        self.assertTrue(torch.isfinite(mixed.grad).all())

    def test_signed_pu_knn_boundary_has_inward_known_and_outward_unknown_gradients(self):
        bank = [torch.tensor([[1.0, 0.0], [0.99, 0.1]])]
        radii = torch.tensor([0.3])
        known = torch.tensor([[0.0, 1.0]], requires_grad=True)
        labels = torch.tensor([0])
        mixed = torch.tensor([[0.98, 0.2]], requires_grad=True)
        loss = signed_pu_knn_support_boundary_loss(
            mixed,
            bank,
            radii,
            known,
            labels,
            k=1,
            margin=0.05,
            known_prior=0.2,
            risk_mode="hard_nnpu",
        )
        self.assertGreater(float(loss), 0.0)
        loss.backward()
        self.assertIsNotNone(known.grad)
        self.assertIsNotNone(mixed.grad)
        self.assertTrue(torch.isfinite(known.grad).all())
        self.assertTrue(torch.isfinite(mixed.grad).all())

        known_step = known.detach() - 0.05 * known.grad
        mixed_step = mixed.detach() - 0.05 * mixed.grad
        support_direction = torch.tensor([[1.0, 0.0]])
        known_before = F.cosine_similarity(known.detach(), support_direction).item()
        known_after = F.cosine_similarity(known_step, support_direction).item()
        mixed_before = F.cosine_similarity(mixed.detach(), support_direction).item()
        mixed_after = F.cosine_similarity(mixed_step, support_direction).item()
        self.assertGreater(known_after, known_before)
        self.assertLess(mixed_after, mixed_before)

    def test_classwise_knn_support_bank_uses_known_labels_and_restores_mode(self):
        class IdentityFeatureModel(torch.nn.Module):
            def forward(self, images):
                return {"features": images}

        images = torch.tensor(
            [[1.0, 0.0], [0.99, 0.1], [0.0, 1.0], [0.1, 0.99], [-1.0, 0.0]]
        )
        labels = torch.tensor([0, 0, 1, 1, -1])
        raw = labels.clone()
        is_known = (labels >= 0).long()
        indices = torch.arange(len(labels))
        dataset = torch.utils.data.TensorDataset(images, labels, raw, is_known, indices)
        loader = torch.utils.data.DataLoader(dataset, batch_size=3)
        model = IdentityFeatureModel().train()
        bank = collect_classwise_knn_support(
            model, loader, torch.device("cpu"), num_classes=3, k=1, quantile=0.95
        )
        self.assertTrue(model.training)
        self.assertEqual(bank["counts"].tolist(), [2, 2, 0])
        self.assertEqual(len(bank["features_by_class"]), 3)
        self.assertEqual(float(bank["radii"][2]), 0.0)

    def test_classwise_knn_support_bank_restores_torch_rng(self):
        class IdentityFeatureModel(torch.nn.Module):
            def forward(self, images):
                return {"features": images}

        images = torch.tensor(
            [[1.0, 0.0], [0.99, 0.1], [0.0, 1.0], [0.1, 0.99]]
        )
        labels = torch.tensor([0, 0, 1, 1])
        raw = labels.clone()
        is_known = torch.ones_like(labels)
        indices = torch.arange(len(labels))
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(images, labels, raw, is_known, indices),
            batch_size=2,
        )
        model = IdentityFeatureModel()
        state = torch.random.get_rng_state()
        expected = torch.rand(8)
        torch.random.set_rng_state(state)
        collect_classwise_knn_support(
            model, loader, torch.device("cpu"), num_classes=2, k=1, quantile=0.95
        )
        actual = torch.rand(8)
        torch.testing.assert_close(actual, expected)

    def test_classwise_knn_support_can_use_independent_rejection_features(self):
        class RejectionFeatureModel(torch.nn.Module):
            def forward(self, images):
                return {"features": images * 0.0, "rejection_features": images}

        images = torch.tensor(
            [[1.0, 0.0], [0.99, 0.1], [0.0, 1.0], [0.1, 0.99]]
        )
        labels = torch.tensor([0, 0, 1, 1])
        metadata = torch.arange(len(labels))
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                images, labels, labels.clone(), torch.ones_like(labels), metadata
            ),
            batch_size=2,
        )
        bank = collect_classwise_knn_support(
            RejectionFeatureModel(),
            loader,
            torch.device("cpu"),
            num_classes=2,
            k=1,
            quantile=0.95,
            feature_key="rejection_features",
        )
        self.assertEqual(bank["counts"].tolist(), [2, 2])
        self.assertEqual(bank["features_by_class"][0].shape, (2, 2))

        with self.assertRaisesRegex(ValueError, "feature_key"):
            collect_classwise_knn_support(
                RejectionFeatureModel(), loader, torch.device("cpu"),
                num_classes=2, feature_key="unknown",
            )

    def test_uncertainty_pu_support_weighting_uses_local_support_geometry(self):
        support_bank = {
            "features_by_class": [
                torch.tensor([[1.0, 0.0], [0.99, 0.1], [0.98, 0.2]]),
                torch.tensor([[-1.0, 0.0], [-0.99, 0.1], [-0.98, 0.2]]),
            ],
            "radii": torch.tensor([0.03, 0.03]),
            "counts": torch.tensor([3, 3]),
            "k": 1,
            "quantile": 0.95,
        }
        logits = torch.zeros(2, 2)
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        prototypes = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        weights = compute_uncertainty_pu_unlabeled_weights(
            logits,
            features=features,
            prototypes=prototypes,
            mode="known_support",
            support_bank=support_bank,
        )
        self.assertEqual(tuple(weights.shape), (2,))
        self.assertGreater(float(weights[1]), float(weights[0]))
        self.assertFalse(weights.requires_grad)

    def test_uncertainty_pu_support_weighting_rejects_invalid_bank(self):
        with self.assertRaisesRegex(ValueError, "no classes with valid support radii"):
            compute_uncertainty_pu_unlabeled_weights(
                torch.zeros(2, 2),
                features=torch.ones(2, 2),
                prototypes=torch.ones(2, 2),
                mode="known_support",
                support_bank={
                    "features_by_class": [torch.ones(1, 2)],
                    "radii": torch.tensor([0.0]),
                    "k": 1,
                },
            )

    def test_uncertainty_pu_support_blended_requires_and_uses_support(self):
        bank = {
            "features_by_class": [
                torch.tensor([[1.0, 0.0], [0.99, 0.1]]),
                torch.tensor([[-1.0, 0.0], [-0.99, 0.1]]),
            ],
            "radii": torch.tensor([0.02, 0.02]),
            "counts": torch.tensor([2, 2]),
            "k": 1,
        }
        kwargs = {
            "logits": torch.zeros(2, 2),
            "features": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            "prototypes": torch.tensor([[1.0, 0.0], [-1.0, 0.0]]),
            "support_bank": bank,
            "mode": "support_blended",
        }
        weights = compute_uncertainty_pu_unlabeled_weights(**kwargs)
        self.assertEqual(tuple(weights.shape), (2,))
        self.assertFalse(weights.requires_grad)

    def test_freeze_batchnorm_stats_keeps_affine_parameters_trainable(self):
        model = build_model(3, backbone="resnet18", pretrained=False)
        model.train()
        freeze_batchnorm_stats(model)
        batchnorms = [
            module
            for module in model.modules()
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
        ]
        self.assertTrue(batchnorms)
        self.assertTrue(all(not module.training for module in batchnorms))
        self.assertTrue(all(module.weight.requires_grad and module.bias.requires_grad for module in batchnorms))

    def test_feature_rejector_is_separate_score(self):
        known = {"features": np.asarray([[1.0, 0.0], [0.9, 0.1], [1.0, 0.1]])}
        unknown = {"features": np.asarray([[-1.0, 0.0], [-0.9, -0.1], [-1.0, -0.1]])}
        rejector = fit_feature_rejector(known, unknown, max_samples=10, seed=0)
        outputs = {
            "features": np.asarray([[1.0, 0.0], [-1.0, 0.0]]),
            "entropy": np.zeros(2),
            "epistemic": np.zeros(2),
            "aleatoric": np.zeros(2),
        }
        attach_feature_rejector_score(outputs, rejector)
        self.assertEqual(outputs["feature_rejector_score"].shape, (2,))
        self.assertLess(outputs["feature_rejector_score"][0], outputs["feature_rejector_score"][1])
        score, _ = compute_open_score(outputs, score_mode="feature_rejector")
        np.testing.assert_allclose(score, outputs["feature_rejector_score"])

    def test_support_augmented_rejector_requires_and_uses_support_score(self):
        known = {
            "features": np.asarray([[1.0, 0.0], [0.9, 0.1]]),
            "logits": np.zeros((2, 2)),
            "probs": np.full((2, 2), 0.5),
            "entropy": np.zeros(2),
            "head_uncertainty": np.zeros(2),
            "known_support_score": np.asarray([0.1, 0.2]),
        }
        unknown = {key: value.copy() for key, value in known.items()}
        unknown["features"] = np.asarray([[-1.0, 0.0], [-0.9, -0.1]])
        unknown["known_support_score"] = np.asarray([2.0, 2.1])
        rejector = fit_feature_rejector(
            known, unknown, feature_mode="support_augmented", seed=0
        )
        outputs = {key: value[:1].copy() for key, value in unknown.items()}
        attach_feature_rejector_score(outputs, rejector, feature_mode="support_augmented")
        self.assertIn("feature_rejector_score", outputs)

    def test_soft_pu_feature_rejector_accepts_unlabeled_pool(self):
        known = {"features": np.asarray([[1.0, 0.0], [0.9, 0.1], [1.0, 0.1]])}
        unlabeled = {"features": np.asarray([[-1.0, 0.0], [-0.9, -0.1], [0.8, 0.2]])}
        rejector = fit_pu_feature_rejector(known, unlabeled, max_samples=10, iterations=2, seed=0)
        self.assertEqual(rejector.coef_.shape, (1, 2))

    def test_nnpu_feature_rejector_returns_unknown_score(self):
        known = {"features": np.asarray([[1.0, 0.0], [0.9, 0.1], [1.0, 0.1]])}
        unlabeled = {
            "features": np.asarray(
                [[-1.0, 0.0], [-0.9, -0.1], [0.8, 0.2], [0.7, 0.3]]
            )
        }
        rejector = fit_nnpu_feature_rejector(
            known, unlabeled, known_prior=0.5, iterations=30, seed=0
        )
        known_score = float(rejector.decision_function(np.asarray([[1.0, 0.0]]))[0])
        unknown_score = float(rejector.decision_function(np.asarray([[-1.0, 0.0]]))[0])
        self.assertTrue(np.isfinite([known_score, unknown_score]).all())
        self.assertGreater(unknown_score, known_score)

    def test_nnpu_corrected_risk_subtracts_known_positive_loss(self):
        known_logits = torch.tensor([-2.0, 0.5])
        unlabeled_logits = torch.tensor([1.0, 1.5, 0.0])
        prior = 0.2
        actual = nnpu_binary_risk(
            known_logits, unlabeled_logits, prior, risk_mode="nu_corrected"
        )
        known_as_unknown = F.binary_cross_entropy_with_logits(
            known_logits, torch.zeros_like(known_logits)
        )
        known_as_known = F.binary_cross_entropy_with_logits(
            known_logits, torch.ones_like(known_logits)
        )
        unlabeled_as_unknown = F.binary_cross_entropy_with_logits(
            unlabeled_logits, torch.ones_like(unlabeled_logits)
        )
        expected = prior * known_as_unknown + torch.relu(
            unlabeled_as_unknown - prior * known_as_known
        )
        historical_wrong = prior * known_as_known + torch.relu(
            unlabeled_as_unknown - prior * known_as_unknown
        )
        self.assertTrue(torch.allclose(actual, expected))
        self.assertFalse(torch.allclose(actual, historical_wrong))

    def test_nnpu_weighted_unlabeled_risk_matches_manual_weighted_mean(self):
        known_logits = torch.tensor([-0.5, 0.5])
        unlabeled_logits = torch.tensor([0.0, 2.0, -1.0])
        weights = torch.tensor([1.0, 3.0, 1.0])
        actual = nnpu_binary_risk(
            known_logits,
            unlabeled_logits,
            known_prior=0.2,
            risk_mode="nu_corrected",
            unlabeled_weight=weights,
        )
        known_zero = F.binary_cross_entropy_with_logits(
            known_logits, torch.zeros_like(known_logits)
        )
        known_one = F.binary_cross_entropy_with_logits(
            known_logits, torch.ones_like(known_logits)
        )
        unlabeled_loss = F.binary_cross_entropy_with_logits(
            unlabeled_logits,
            torch.ones_like(unlabeled_logits),
            reduction="none",
        )
        weighted_unlabeled = (unlabeled_loss * weights).sum() / weights.sum()
        expected = 0.2 * known_zero + torch.relu(weighted_unlabeled - 0.2 * known_one)
        self.assertTrue(torch.allclose(actual, expected))

    def test_nnpu_feature_rejector_accepts_aligned_unlabeled_weights(self):
        known = {"features": np.asarray([[1.0, 0.0], [0.9, 0.1], [1.0, 0.1]])}
        unlabeled = {
            "features": np.asarray(
                [[-1.0, 0.0], [-0.9, -0.1], [0.8, 0.2], [0.7, 0.3]]
            )
        }
        rejector = fit_nnpu_feature_rejector(
            known,
            unlabeled,
            known_prior=0.5,
            iterations=20,
            seed=0,
            risk_mode="nu_corrected",
            unlabeled_sample_weight=np.asarray([2.0, 1.0, 1.0, 2.0]),
        )
        scores = rejector.decision_function(np.asarray([[-1.0, 0.0], [1.0, 0.0]]))
        self.assertTrue(np.isfinite(scores).all())

    def test_nnpu_feature_rejector_supports_corrected_nu_risk(self):
        known = {"features": np.asarray([[1.0, 0.0], [0.9, 0.1], [1.0, 0.1]])}
        unlabeled = {
            "features": np.asarray(
                [[-1.0, 0.0], [-0.9, -0.1], [0.8, 0.2], [0.7, 0.3]]
            )
        }
        corrected = fit_nnpu_feature_rejector(
            known,
            unlabeled,
            known_prior=0.5,
            iterations=30,
            seed=0,
            risk_mode="nu_corrected",
        )
        score = corrected.decision_function(np.asarray([[-1.0, 0.0], [1.0, 0.0]]))
        self.assertTrue(np.isfinite(score).all())
        self.assertGreater(score[0], score[1])

    def test_nnpu_score_margin_regularizer_is_optional_and_finite(self):
        known = {"features": np.asarray([[1.0, 0.0], [0.9, 0.1], [1.0, 0.1]])}
        unlabeled = {
            "features": np.asarray(
                [[-1.0, 0.0], [-0.9, -0.1], [0.8, 0.2], [0.7, 0.3]]
            )
        }
        rejector = fit_nnpu_feature_rejector(
            known,
            unlabeled,
            known_prior=0.5,
            iterations=20,
            seed=0,
            risk_mode="nu_corrected",
            score_margin_weight=0.1,
            score_margin=0.2,
        )
        scores = rejector.decision_function(np.asarray([[1.0, 0.0], [-1.0, 0.0]]))
        self.assertTrue(np.isfinite(scores).all())

    def test_nnpu_feature_rejector_supports_stratified_known_sampling(self):
        known = {
            "features": np.asarray(
                [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]] * 3,
                dtype=np.float32,
            ),
            "labels": np.asarray([0, 0, 1, 1] * 3),
        }
        unlabeled = {
            "features": np.asarray(
                [[-1.0, 0.0], [-0.9, -0.1], [0.0, -1.0], [0.1, -0.9]],
                dtype=np.float32,
            )
        }
        rejector = fit_nnpu_feature_rejector(
            known,
            unlabeled,
            known_prior=0.5,
            max_samples=4,
            iterations=20,
            seed=0,
            risk_mode="nu_corrected",
            stratified_known=True,
        )
        scores = rejector.decision_function(np.asarray([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32))
        self.assertTrue(np.isfinite(scores).all())

    def test_nnpu_feature_rejector_rejects_unknown_risk_mode(self):
        known = {"features": np.asarray([[1.0, 0.0], [0.9, 0.1]])}
        unlabeled = {"features": np.asarray([[-1.0, 0.0], [-0.9, -0.1]])}
        with self.assertRaisesRegex(ValueError, "risk_mode"):
            fit_nnpu_feature_rejector(known, unlabeled, risk_mode="invalid")

    def test_nnpu_mlp_rejector_returns_finite_unknown_scores(self):
        known = {"features": np.asarray([[1.0, 0.0], [0.9, 0.1], [1.0, 0.1]])}
        unlabeled = {
            "features": np.asarray(
                [[-1.0, 0.0], [-0.9, -0.1], [0.8, 0.2], [0.7, 0.3]]
            )
        }
        rejector = fit_nnpu_feature_rejector(
            known,
            unlabeled,
            known_prior=0.5,
            iterations=30,
            seed=0,
            risk_mode="nu_corrected",
            model_type="mlp",
        )
        scores = rejector.decision_function(
            np.asarray([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        )
        self.assertEqual(scores.shape, (2,))
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(rejector.predict_proba(np.asarray([[0.0, 0.0]])).shape, (1, 2))

    def test_virtual_outlier_rejector_uses_known_features_only(self):
        rng = np.random.default_rng(0)
        features = np.concatenate(
            [rng.normal(loc=-1.0, scale=0.1, size=(8, 3)),
             rng.normal(loc=1.0, scale=0.1, size=(8, 3))], axis=0
        ).astype(np.float32)
        outputs = {"features": features, "labels": np.array([0] * 8 + [1] * 8)}
        rejector = fit_virtual_outlier_rejector(outputs, max_samples=8, seed=0)
        self.assertTrue(hasattr(rejector, "predict_proba"))

    def test_known_support_detector_scores_far_features_higher(self):
        known = {
            "features": np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]),
            "labels": np.asarray([0, 0, 1, 1]),
        }
        support = fit_known_support_rejector(known, quantile=0.95)
        outputs = {"features": np.asarray([[1.0, 0.0], [-1.0, 0.0]])}
        attach_known_support_score(outputs, support)
        self.assertGreater(outputs["known_support_score"][1], outputs["known_support_score"][0])

    def test_known_conformal_support_scores_far_features_higher(self):
        known = {
            "features": np.asarray(
                [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], dtype=np.float32
            ),
            "labels": np.asarray([0, 0, 1, 1]),
        }
        calibration = {
            "features": np.asarray(
                [[0.98, 0.02], [0.88, 0.12], [0.02, 0.98], [0.12, 0.88]],
                dtype=np.float32,
            )
        }
        model = fit_known_conformal_support_rejector(known, calibration, quantile=0.95)
        outputs = {"features": np.asarray([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)}
        attach_known_conformal_support_score(outputs, model)
        self.assertTrue(np.isfinite(outputs["known_conformal_score"]).all())
        self.assertGreater(outputs["known_conformal_score"][1], outputs["known_conformal_score"][0])

    def test_class_split_validation_rejects_overlap_and_wrong_count(self):
        with self.assertRaises(ValueError):
            validate_class_split([0, 1, 2], [0, 1], [1, 2], num_known=2)
        with self.assertRaises(ValueError):
            validate_class_split([0, 1, 2], [0], [1], num_known=1)

    def test_class_split_file_is_validated_before_loading(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "split.json"
            path.write_text(
                '{"known_classes": [0, 1], "novel_classes": [1, 2]}',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                make_class_split([0, 1, 2], 2, 0, str(path))

    def test_stratified_known_split_keeps_each_class_in_train_and_val(self):
        labels = [label for label in range(4) for _ in range(10)]
        train_indices, val_indices = split_known_indices(
            len(labels), val_ratio=0.2, seed=7, labels=labels
        )
        train_labels = {labels[index] for index in train_indices}
        val_labels = {labels[index] for index in val_indices}
        self.assertEqual(train_labels, set(range(4)))
        self.assertEqual(val_labels, set(range(4)))
        self.assertEqual(len(train_indices) + len(val_indices), len(labels))

    def test_default_known_split_remains_random_compatible(self):
        random_split = split_known_indices(20, val_ratio=0.2, seed=7)
        explicit_random = split_known_indices(20, val_ratio=0.2, seed=7, labels=None)
        self.assertEqual(random_split, explicit_random)

    def test_stratified_limit_keeps_each_class_when_budget_allows(self):
        dataset = torch.utils.data.TensorDataset(
            torch.zeros(12, 1),
            torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]),
        )
        limited = limit_dataset(
            dataset,
            max_items=8,
            seed=9,
            labels=[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
        )
        selected_labels = {int(limited[index][1]) for index in range(len(limited))}
        self.assertEqual(selected_labels, {0, 1, 2, 3})
        self.assertEqual(len(limited), 8)

    def test_stratified_split_handles_subset_without_changing_dataset_contract(self):
        base = torch.utils.data.TensorDataset(
            torch.arange(20).float().unsqueeze(1),
            torch.tensor([0] * 5 + [1] * 5 + [2] * 5 + [3] * 5),
        )
        subset = torch.utils.data.Subset(base, list(range(16)))
        self.assertEqual(_known_labels(subset), [0] * 5 + [1] * 5 + [2] * 5 + [3])
        train, val = split_known_indices(
            len(subset), val_ratio=0.25, seed=4,
            labels=[int(subset[index][1]) for index in range(len(subset))],
        )
        self.assertEqual(len(train) + len(val), len(subset))
        self.assertTrue(set(int(subset[index][1]) for index in val))

    def test_calibration_split_is_disjoint_complete_and_stratified(self):
        labels = torch.tensor([label for label in range(4) for _ in range(20)])
        dataset = torch.utils.data.TensorDataset(torch.arange(80).float().unsqueeze(1), labels)
        selection, calibration = split_validation_for_calibration(
            dataset, calibration_ratio=0.4, seed=19, mode="stratified"
        )
        selection_indices = set(selection.indices)
        calibration_indices = set(calibration.indices)
        self.assertFalse(selection_indices & calibration_indices)
        self.assertEqual(selection_indices | calibration_indices, set(range(len(dataset))))
        self.assertEqual(len(calibration), 32)
        self.assertEqual(
            {int(dataset[index][1]) for index in selection_indices}, set(range(4))
        )
        self.assertEqual(
            {int(dataset[index][1]) for index in calibration_indices}, set(range(4))
        )

    def test_dataset_source_indices_resolves_nested_subsets_and_concat(self):
        base = torch.utils.data.TensorDataset(torch.arange(12).float().unsqueeze(1))
        nested = torch.utils.data.Subset(
            torch.utils.data.Subset(base, [3, 7, 9, 11]), [1, 3]
        )
        self.assertEqual(dataset_source_indices(nested), [7, 11])
        combined = torch.utils.data.ConcatDataset(
            [nested, torch.utils.data.Subset(base, [0, 2])]
        )
        self.assertEqual(dataset_source_indices(combined), [7, 11, 2, 4])

    def test_dataset_source_keys_distinguish_cifar_train_and_test_views(self):
        train = OpenSetCIFAR100(
            root=str(PROJECT_ROOT / "data"),
            known_classes=list(range(60)),
            train=True,
            transform=None,
            download=False,
            include_unknown=True,
        )
        test = OpenSetCIFAR100(
            root=str(PROJECT_ROOT / "data"),
            known_classes=list(range(60)),
            train=False,
            transform=None,
            download=False,
            include_unknown=True,
        )
        self.assertTrue(set(dataset_source_keys(train)).isdisjoint(dataset_source_keys(test)))

    def test_calibration_overlap_control_matches_size_and_selection(self):
        labels = torch.tensor([label for label in range(4) for _ in range(20)])
        dataset = torch.utils.data.TensorDataset(torch.arange(80).float().unsqueeze(1), labels)
        disjoint_selection, disjoint_calibration = split_validation_for_calibration(
            dataset, calibration_ratio=0.4, seed=19, mode="stratified"
        )
        overlap_selection, overlap_calibration = split_validation_for_calibration(
            dataset,
            calibration_ratio=0.4,
            seed=19,
            mode="stratified",
            overlap_control=True,
        )
        self.assertEqual(disjoint_selection.indices, overlap_selection.indices)
        self.assertEqual(len(disjoint_calibration), len(overlap_calibration))
        self.assertEqual(len(overlap_calibration), 32)
        self.assertTrue(set(overlap_calibration.indices) <= set(overlap_selection.indices))
        self.assertFalse(
            set(disjoint_calibration.indices) & set(disjoint_selection.indices)
        )
        with self.assertRaisesRegex(ValueError, "calibration_ratio <= 0.5"):
            split_validation_for_calibration(
                dataset,
                calibration_ratio=0.6,
                seed=19,
                mode="stratified",
                overlap_control=True,
            )

    def test_zero_calibration_ratio_preserves_legacy_dataset(self):
        dataset = torch.utils.data.TensorDataset(torch.zeros(8, 1), torch.arange(8) % 2)
        selection, calibration = split_validation_for_calibration(
            dataset, calibration_ratio=0.0, seed=3
        )
        self.assertIs(selection, dataset)
        self.assertIsNone(calibration)

    def test_calibration_ratio_is_available_for_training_and_discovery(self):
        train_args = parse_args(["train_student", "--calibration-ratio", "0.5"])
        discover_args = parse_args(
            ["discover", "--calibration-ratio", "0.5", "--calibration-overlap-control"]
        )
        self.assertEqual(train_args.calibration_ratio, 0.5)
        self.assertEqual(discover_args.calibration_ratio, 0.5)
        self.assertTrue(discover_args.calibration_overlap_control)

    def test_uncertainty_kd_is_explicit_opt_in(self):
        self.assertEqual(parse_args(["train_student"]).kd_mode, "standard")
        self.assertEqual(
            parse_args(["train_student", "--kd-mode", "uncertainty"]).kd_mode,
            "uncertainty",
        )
        self.assertEqual(
            parse_args(["train_student", "--kd-mode", "decoupled"]).kd_mode,
            "decoupled",
        )
        self.assertEqual(
            parse_args(
                ["train_student", "--kd-mode", "uncertainty_decoupled"]
            ).kd_mode,
            "uncertainty_decoupled",
        )
        self.assertEqual(
            parse_args(
                ["train_student", "--kd-mode", "uncertainty_target_repair"]
            ).kd_mode,
            "uncertainty_target_repair",
        )
        self.assertEqual(
            parse_args(
                ["train_student", "--kd-mode", "teacher_error_repair"]
            ).kd_mode,
            "teacher_error_repair",
        )
        self.assertEqual(
            parse_args(
                ["train_student", "--kd-mode", "uncertainty_error_repair"]
            ).kd_mode,
            "uncertainty_error_repair",
        )
        self.assertEqual(
            parse_args(
                ["train_student", "--kd-mode", "confidence_target_repair"]
            ).kd_mode,
            "confidence_target_repair",
        )

    def test_decoupled_kd_modes_log_components_gradients_and_parameter_updates(self):
        class TinyKDModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(3, 5)
                self.classifier = torch.nn.Linear(5, 3)
                self.projector = torch.nn.Linear(5, 4)
                self.uncertainty_head = torch.nn.Linear(5, 1)
                self.dropout_p = 0.0

            def forward(self, images, stochastic=False):
                features = self.encoder(images.mean(dim=(2, 3)))
                return {
                    "logits": self.classifier(features),
                    "features": features,
                    "proj": F.normalize(self.projector(features), dim=-1),
                    "uncertainty": torch.sigmoid(
                        self.uncertainty_head(features)
                    ).squeeze(-1),
                }

        torch.manual_seed(821)
        initial_student = TinyKDModel()
        teacher = TinyKDModel()
        images = torch.rand(6, 3, 8, 8)
        labels = torch.tensor([0, 1, 2, 0, 1, 2])
        loader = [
            (images, labels, labels, torch.ones(6, dtype=torch.bool), torch.arange(6))
        ]
        results = {}
        for mode in ("decoupled", "uncertainty_decoupled"):
            student = copy.deepcopy(initial_student)
            optimizer = torch.optim.SGD(student.parameters(), lr=0.05)
            stats = train_one_epoch_student(
                student,
                teacher,
                loader,
                optimizer,
                torch.device("cpu"),
                kd_mode=mode,
                kd_uncertainty_source="head",
                uncertainty_weight_mode="mean_normalized",
                alpha_kd=1.0,
                alpha_unc=0.0,
                alpha_feat_kd=0.0,
                alpha_supcon=0.0,
                alpha_proto=0.0,
                audit_loss_gradients=True,
            )
            results[mode] = stats
            self.assertGreater(stats["kd_target"], 0.0)
            self.assertGreater(stats["kd_non_target"], 0.0)
            self.assertGreater(stats["kd_non_target_weighted"], 0.0)
            self.assertGreater(stats["gradient_audit_grad_norm_kd"], 0.0)
            self.assertGreater(stats["student_classifier_update_norm"], 0.0)

        self.assertFalse(results["decoupled"]["kd_uncertainty_weight_applied"])
        self.assertTrue(results["uncertainty_decoupled"]["kd_uncertainty_weight_applied"])
        self.assertAlmostEqual(
            results["decoupled"]["kd_target"],
            results["uncertainty_decoupled"]["kd_target"],
            places=7,
        )

    def test_centered_feature_kd_enters_student_objective_and_records_gradient(self):
        class TinyFeatureKDModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(3, 5)
                self.classifier = torch.nn.Linear(5, 3)
                self.projector = torch.nn.Linear(5, 4)
                self.uncertainty_head = torch.nn.Linear(5, 1)
                self.dropout_p = 0.0

            def forward(self, images, stochastic=False):
                features = self.encoder(images.mean(dim=(2, 3)))
                return {
                    "logits": self.classifier(features),
                    "features": features,
                    "proj": F.normalize(self.projector(features), dim=-1),
                    "uncertainty": torch.sigmoid(
                        self.uncertainty_head(features)
                    ).squeeze(-1),
                }

        torch.manual_seed(822)
        student = TinyFeatureKDModel()
        teacher = TinyFeatureKDModel()
        images = torch.rand(8, 3, 8, 8)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
        loader = [
            (images, labels, labels, torch.ones(8, dtype=torch.bool), torch.arange(8))
        ]
        optimizer = torch.optim.SGD(student.parameters(), lr=0.05)
        stats = train_one_epoch_student(
            student,
            teacher,
            loader,
            optimizer,
            torch.device("cpu"),
            kd_mode="standard",
            alpha_kd=1.0,
            alpha_unc=0.0,
            alpha_feat_kd=0.0,
            alpha_centered_feat_kd=0.1,
            alpha_supcon=0.0,
            alpha_proto=0.0,
            audit_loss_gradients=True,
        )
        self.assertGreater(stats["centered_feat_kd"], 0.0)
        self.assertGreater(stats["centered_feat_kd_active_fraction"], 0.0)
        self.assertGreater(
            stats["gradient_audit_grad_norm_centered_feat_kd_term"], 0.0
        )
        self.assertGreater(stats["student_classifier_update_norm"], 0.0)

    def test_bundle_builder_forwards_calibration_overlap_control(self):
        args = parse_args([
            "train_student",
            "--calibration-ratio", "0.4",
            "--calibration-overlap-control",
            "--open-val-ratio", "0.2",
        ])
        with patch("train.build_data_bundle", return_value="bundle") as mocked:
            self.assertEqual(build_bundle_from_args(args), "bundle")
        kwargs = mocked.call_args.kwargs
        self.assertEqual(kwargs["calibration_ratio"], 0.4)
        self.assertTrue(kwargs["calibration_overlap_control"])
        self.assertEqual(kwargs["open_val_ratio"], 0.2)

    def test_known_split_mode_is_exposed_on_all_commands(self):
        args = parse_args(["train_teacher", "--known-split-mode", "stratified"])
        self.assertEqual(args.known_split_mode, "stratified")

    def test_cifar_protocols_have_expected_semantic_structure(self):
        fine_names = [f"fine_{i}" for i in range(100)]
        coarse_names = [f"coarse_{i}" for i in range(20)]
        fine_to_coarse = {fine_id: fine_id // 5 for fine_id in range(100)}
        protocols = build_protocols(fine_names, coarse_names, fine_to_coarse, seed=42)

        self.assertEqual(set(protocols), {"random", "semantic_hard", "semantic_isolated"})
        for protocol in protocols.values():
            self.assertEqual(len(protocol["known_classes"]), 60)
            self.assertEqual(len(protocol["novel_classes"]), 40)
            self.assertEqual(
                set(protocol["known_classes"]) | set(protocol["novel_classes"]),
                set(range(100)),
            )
        hard_counts = {
            coarse_id: sum(
                fine_to_coarse[fine_id] == coarse_id
                for fine_id in protocols["semantic_hard"]["known_classes"]
            )
            for coarse_id in range(20)
        }
        self.assertEqual(set(hard_counts.values()), {3})
        isolated_counts = {
            coarse_id: sum(
                fine_to_coarse[fine_id] == coarse_id
                for fine_id in protocols["semantic_isolated"]["known_classes"]
            )
            for coarse_id in range(20)
        }
        self.assertEqual(set(isolated_counts.values()), {0, 5})

    def test_semantic_hard_split_is_seeded_and_independent(self):
        fine_names = [f"fine_{i}" for i in range(100)]
        coarse_names = [f"coarse_{i}" for i in range(20)]
        fine_to_coarse = {fine_id: fine_id // 5 for fine_id in range(100)}

        split_a = build_protocols(fine_names, coarse_names, fine_to_coarse, seed=17)[
            "semantic_hard"
        ]
        split_a_repeat = build_protocols(
            fine_names, coarse_names, fine_to_coarse, seed=17
        )["semantic_hard"]
        split_b = build_protocols(fine_names, coarse_names, fine_to_coarse, seed=18)[
            "semantic_hard"
        ]

        self.assertEqual(split_a["known_classes"], split_a_repeat["known_classes"])
        self.assertNotEqual(split_a["known_classes"], split_b["known_classes"])
        self.assertEqual(split_a["metadata"]["seed"], 17)
        self.assertEqual(split_b["metadata"]["seed"], 18)
        for split in (split_a, split_b):
            counts = {
                coarse_id: sum(
                    fine_to_coarse[fine_id] == coarse_id
                    for fine_id in split["known_classes"]
                )
                for coarse_id in range(20)
            }
            self.assertEqual(set(counts.values()), {3})

    def test_teacher_proxy_anchor_arguments_are_available(self):
        args = parse_args(["train_teacher"])
        self.assertEqual(args.alpha_proxy_anchor, 0.0)
        self.assertEqual(args.proxy_anchor_alpha, 32.0)
        self.assertEqual(args.proxy_anchor_margin, 0.1)

    def test_imagefolder_requires_separate_train_and_test_roots(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                build_data_bundle("imagefolder", root, 1, 0, 32)

    def test_imagefolder_rejects_official_stanford_dogs_layout(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            (root_path / "images" / "Images").mkdir(parents=True)
            (root_path / "lists").mkdir()
            (root_path / "lists" / "train_list.mat").touch()
            (root_path / "lists" / "test_list.mat").touch()
            with self.assertRaisesRegex(ValueError, "sealed Stanford Dogs protocol"):
                build_data_bundle("imagefolder", root, 1, 0, 32)

    def test_imagefolder_maps_known_classes_by_name_and_tracks_mixed_prior(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            for class_name, color in (("class_a", (255, 0, 0)), ("class_b", (0, 255, 0))):
                class_dir = root_path / class_name
                class_dir.mkdir()
                Image.new("RGB", (8, 8), color).save(class_dir / "sample.png")

            # ImageFolder's raw integer order is alphabetical (a=0, b=1),
            # while the model's known-label order here deliberately contains
            # only class_b. The mapping must use class names, not raw ids.
            open_dataset = OpenSetImageFolder(root, ["class_b"], include_unknown=True)
            unknown_item = open_dataset[0]
            known_item = open_dataset[1]
            self.assertEqual((unknown_item[1], unknown_item[2], unknown_item[3]), (-1, 0, 0))
            self.assertEqual((known_item[1], known_item[2], known_item[3]), (0, 1, 1))
            self.assertEqual(_known_flags(open_dataset), [False, True])
            self.assertAlmostEqual(known_proportion(open_dataset), 0.5)
            self.assertEqual(len(unknown_subset(open_dataset)), 1)

            known_only = OpenSetImageFolder(root, ["class_b"], include_unknown=False)
            self.assertEqual(len(known_only), 1)
            self.assertEqual(_known_labels(known_only), [0])

    def test_novelty_weight_power_sharpens_without_reordering(self):
        weights = torch.tensor([0.0, 0.25, 0.5, 1.0])
        torch.testing.assert_close(power_novelty_weights(weights), weights)
        sharpened = power_novelty_weights(weights, power=4.0)
        torch.testing.assert_close(sharpened, torch.tensor([0.0, 0.00390625, 0.0625, 1.0]))
        self.assertTrue(torch.all(sharpened[1:] <= weights[1:]))
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            power_novelty_weights(weights, power=0.0)

    def test_cross_view_min_uncertainty_requires_both_views_to_agree(self):
        first = torch.tensor([0.9, 0.2, 0.7])
        second = torch.tensor([0.3, 0.8, 0.6])
        weights = cross_view_min_uncertainty(first, second)
        torch.testing.assert_close(weights, torch.tensor([0.3, 0.2, 0.6]))
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            cross_view_min_uncertainty(first, second[:2])

    def test_discover_arguments_stay_in_sync_with_runtime(self):
        args = parse_args(
            [
                "discover",
                "--open-val-ratio", "0.2",
                "--temperature-calibration",
                "--calibration-bins", "10",
                "--auto-calibrate-score",
                "--score-mode", "odin_msp",
                "--odin-epsilon", "0.001",
                "--odin-temperature", "1000",
                "--max-auto-clusters", "48",
                "--threshold-policy", "open_known_coverage",
                "--react-percentile", "99.5",
            ]
        )

        self.assertEqual(args.command, "discover")
        self.assertEqual(args.open_val_ratio, 0.2)
        self.assertTrue(args.temperature_calibration)
        self.assertEqual(args.calibration_bins, 10)
        self.assertTrue(args.auto_calibrate_score)
        self.assertEqual(args.score_mode, "odin_msp")
        self.assertAlmostEqual(args.odin_epsilon, 0.001)
        self.assertAlmostEqual(args.odin_temperature, 1000.0)
        self.assertEqual(args.max_auto_clusters, 48)
        self.assertEqual(args.threshold_policy, "open_known_coverage")
        self.assertAlmostEqual(args.react_percentile, 99.5)

    def test_open_validation_is_reserved_from_train_splits_not_test(self):
        def make_dataset(start, count, known):
            ids = torch.arange(start, start + count)
            labels = torch.zeros(count, dtype=torch.long) if known else torch.full((count,), -1)
            known_flags = torch.ones(count, dtype=torch.long) if known else torch.zeros(count, dtype=torch.long)
            return torch.utils.data.TensorDataset(
                torch.zeros(count, 3, 2, 2), labels, ids, known_flags, ids
            )

        known_train = make_dataset(0, 20, known=True)
        known_val = make_dataset(100, 20, known=True)
        unknown_pool = make_dataset(200, 40, known=False)
        untouched_test = make_dataset(300, 30, known=False)
        val_cal, open_val, discovery = build_open_validation_and_discovery(
            known_train,
            known_val,
            unknown_pool,
            open_val_ratio=0.25,
            seed=7,
            discovery_pool_mode="unknown",
        )

        ids = lambda dataset: {int(dataset[index][4]) for index in range(len(dataset))}
        cal_ids = ids(val_cal)
        open_ids = ids(open_val)
        discovery_ids = ids(discovery)
        test_ids = ids(untouched_test)

        self.assertTrue(cal_ids.isdisjoint(open_ids))
        self.assertTrue(open_ids.isdisjoint(discovery_ids))
        self.assertTrue(open_ids.isdisjoint(test_ids))
        self.assertTrue(discovery_ids.isdisjoint(test_ids))
        self.assertTrue(all(100 <= sample_id < 120 for sample_id in cal_ids))
        self.assertTrue(any(100 <= sample_id < 120 for sample_id in open_ids))
        self.assertTrue(any(200 <= sample_id < 240 for sample_id in open_ids))

    def test_mixed_discovery_reserves_disjoint_known_samples(self):
        def make_dataset(start, count, known):
            ids = torch.arange(start, start + count)
            labels = torch.zeros(count, dtype=torch.long) if known else torch.full((count,), -1)
            known_flags = torch.ones(count, dtype=torch.long) if known else torch.zeros(count, dtype=torch.long)
            return torch.utils.data.TensorDataset(
                torch.zeros(count, 3, 2, 2), labels, ids, known_flags, ids
            )

        known = make_dataset(0, 20, known=True)
        unknown = make_dataset(100, 12, known=False)
        supervised, known_pool = split_known_for_discovery(known, 0.25, seed=11)
        _, _, mixed = build_open_validation_and_discovery(
            supervised,
            make_dataset(200, 4, known=True),
            unknown,
            open_val_ratio=0.0,
            seed=11,
            discovery_pool_mode="mixed",
            known_discovery_pool=known_pool,
        )
        ids = lambda dataset: {int(dataset[index][4]) for index in range(len(dataset))}
        supervised_ids = ids(supervised)
        known_pool_ids = ids(known_pool)
        mixed_ids = ids(mixed)
        self.assertTrue(supervised_ids.isdisjoint(known_pool_ids))
        self.assertTrue(known_pool_ids.issubset(mixed_ids))
        self.assertTrue({100, 101}.issubset(mixed_ids))

    def test_matched_pool_protocol_holds_supervision_and_pool_size_constant(self):
        def make_dataset(start, count, known):
            ids = torch.arange(start, start + count)
            labels = torch.zeros(count, dtype=torch.long) if known else torch.full((count,), -1)
            flags = torch.ones(count, dtype=torch.long) if known else torch.zeros(count, dtype=torch.long)
            return torch.utils.data.TensorDataset(
                torch.zeros(count, 3, 2, 2), labels, ids, flags, ids
            )

        known = make_dataset(0, 40, known=True)
        unknown = make_dataset(100, 80, known=False)
        supervised, reserved_known = split_known_for_discovery(
            known, 0.25, seed=11
        )
        pure = build_open_validation_and_discovery(
            supervised,
            make_dataset(300, 10, known=True),
            unknown,
            open_val_ratio=0.0,
            seed=23,
            discovery_pool_mode="unknown",
            known_discovery_pool=reserved_known,
            matched_discovery_pool=True,
            matched_pool_size=20,
            matched_known_prior=0.2,
        )[2]
        mixed = build_open_validation_and_discovery(
            supervised,
            make_dataset(300, 10, known=True),
            unknown,
            open_val_ratio=0.0,
            seed=23,
            discovery_pool_mode="mixed",
            known_discovery_pool=reserved_known,
            matched_discovery_pool=True,
            matched_pool_size=20,
            matched_known_prior=0.2,
        )[2]

        ids = lambda dataset: {int(dataset[index][4]) for index in range(len(dataset))}
        train_ids = ids(supervised)
        pure_unknown_ids = ids(pure)
        mixed_ids = ids(mixed)
        mixed_known_ids = {
            int(mixed[index][4]) for index in range(len(mixed)) if int(mixed[index][3]) == 1
        }
        mixed_unknown_ids = mixed_ids - mixed_known_ids

        self.assertEqual(len(pure), 20)
        self.assertEqual(len(mixed), 20)
        self.assertEqual(len(supervised), 30)
        self.assertEqual(known_proportion(pure), 0.0)
        self.assertAlmostEqual(known_proportion(mixed), 0.2)
        self.assertTrue(train_ids.isdisjoint(mixed_ids))
        self.assertTrue(mixed_unknown_ids.issubset(pure_unknown_ids))

    def test_matched_pool_requires_enough_reserved_known_and_unknown_samples(self):
        def make_dataset(start, count, known):
            ids = torch.arange(start, start + count)
            labels = torch.zeros(count, dtype=torch.long) if known else torch.full((count,), -1)
            flags = torch.ones(count, dtype=torch.long) if known else torch.zeros(count, dtype=torch.long)
            return torch.utils.data.TensorDataset(
                torch.zeros(count, 3, 2, 2), labels, ids, flags, ids
            )

        with self.assertRaisesRegex(ValueError, "Not enough reserved known"):
            build_open_validation_and_discovery(
                make_dataset(0, 8, known=True),
                make_dataset(20, 2, known=True),
                make_dataset(40, 10, known=False),
                open_val_ratio=0.0,
                seed=1,
                discovery_pool_mode="mixed",
                matched_discovery_pool=True,
                matched_pool_size=10,
                matched_known_prior=0.5,
            )

    def test_mixed_discovery_rejects_reusing_supervised_known_samples(self):
        dataset = torch.utils.data.TensorDataset(
            torch.zeros(4, 3, 2, 2),
            torch.zeros(4, dtype=torch.long),
            torch.arange(4),
            torch.ones(4, dtype=torch.long),
            torch.arange(4),
        )
        with self.assertRaises(ValueError):
            build_open_validation_and_discovery(
                dataset,
                dataset,
                dataset,
                open_val_ratio=0.0,
                seed=1,
                discovery_pool_mode="mixed",
            )

    def test_train_student_proxy_arguments_are_available(self):
        args = parse_args(
            [
                "train_student",
                "--alpha-proxy", "0.2",
                "--proxy-temperature", "0.07",
                "--uncertainty-weight-min", "0.5",
                "--uncertainty-weight-max", "1.0",
                "--discovery-pool",
                "--discovery-pool-mode", "mixed",
                "--rejector-strict-mixed",
                "--alpha-discovery-selective-energy", "0.1",
                "--alpha-discovery-uniform", "0.07",
                "--discovery-uniform-warmup-epochs", "1",
                "--discovery-uniform-ramp-epochs", "2",
                "--discovery-select-ratio", "0.25",
                "--discovery-select-mode", "consensus",
                "--discovery-selection-model", "ema",
                "--discovery-ema-decay", "0.95",
                "--discovery-neighbor-filter",
                "--discovery-neighbor-k", "3",
                "--discovery-neighbor-min-votes", "2",
                "--discovery-soft-weighting",
                "--discovery-neighbor-temperature", "0.3",
                "--alpha-discovery-feature-margin", "0.05",
                "--discovery-feature-margin", "0.2",
                "--discovery-feature-margin-weight-power", "4.0",
                "--discovery-feature-margin-weight-source", "cross_view_min_uncertainty",
                "--discovery-selective-warmup-epochs", "1",
            "--discovery-selective-ramp-epochs", "2",
                "--uncertainty-separation-warmup-epochs", "1",
                "--uncertainty-separation-ramp-epochs", "2",
                "--outlier-dataset", "cifar10",
                "--outlier-data-root", ".\\data",
                "--alpha-outlier-feature-margin", "0.05",
                "--outlier-feature-margin", "0.15",
            ]
        )

        self.assertEqual(args.command, "train_student")
        self.assertAlmostEqual(args.alpha_proxy, 0.2)
        self.assertAlmostEqual(args.proxy_temperature, 0.07)
        self.assertAlmostEqual(args.uncertainty_weight_min, 0.5)
        self.assertAlmostEqual(args.uncertainty_weight_max, 1.0)
        self.assertEqual(args.discovery_pool_mode, "mixed")
        self.assertAlmostEqual(args.discovery_feature_margin_weight_power, 4.0)
        self.assertEqual(
            args.discovery_feature_margin_weight_source,
            "cross_view_min_uncertainty",
        )
        self.assertEqual(
            args.discovery_uncertainty_feature_margin_mode,
            "soft_weighted",
        )
        self.assertTrue(args.rejector_strict_mixed)
        self.assertAlmostEqual(args.alpha_discovery_selective_energy, 0.1)
        self.assertAlmostEqual(args.alpha_discovery_uniform, 0.07)
        self.assertEqual(args.discovery_uniform_warmup_epochs, 1)
        self.assertEqual(args.discovery_uniform_ramp_epochs, 2)
        self.assertAlmostEqual(args.discovery_select_ratio, 0.25)

    def test_matched_discovery_pool_protocol_arguments_are_available(self):
        args = parse_args(
            [
                "train_student",
                "--matched-discovery-pool",
                "--matched-pool-size", "5400",
                "--matched-known-prior", "0.2",
                "--mixed-known-pool-ratio", "0.05",
            ]
        )
        self.assertTrue(args.matched_discovery_pool)
        self.assertEqual(args.matched_pool_size, 5400)
        self.assertAlmostEqual(args.matched_known_prior, 0.2)
        self.assertAlmostEqual(args.mixed_known_pool_ratio, 0.05)

    def test_knn_boundary_options_are_exposed_with_safe_defaults(self):
        defaults = parse_args(["train_student"])
        self.assertEqual(defaults.alpha_discovery_knn_boundary, 0.0)
        self.assertEqual(defaults.alpha_discovery_rejection_knn_boundary, 0.0)
        self.assertEqual(defaults.discovery_rejection_boundary_warmup_epochs, 0)
        self.assertEqual(defaults.discovery_rejection_boundary_ramp_epochs, 0)
        self.assertEqual(defaults.discovery_rejection_boundary_stop_epoch, 0)
        self.assertEqual(defaults.discovery_knn_k, 5)
        args = parse_args(
            [
                "train_student",
                "--alpha-discovery-knn-boundary", "0.1",
                "--alpha-discovery-rejection-knn-boundary", "0.2",
                "--discovery-knn-k", "3",
                "--discovery-knn-quantile", "0.9",
                "--discovery-knn-margin", "0.03",
            ]
        )
        self.assertAlmostEqual(args.alpha_discovery_knn_boundary, 0.1)
        self.assertAlmostEqual(args.alpha_discovery_rejection_knn_boundary, 0.2)
        self.assertEqual(args.discovery_knn_k, 3)
        self.assertAlmostEqual(args.discovery_knn_quantile, 0.9)
        self.assertAlmostEqual(args.discovery_knn_margin, 0.03)

        boundary_args = parse_args(
            [
                "train_student",
                "--discovery-rejection-boundary-warmup-epochs", "1",
                "--discovery-rejection-boundary-ramp-epochs", "2",
                "--discovery-rejection-boundary-stop-epoch", "4",
            ]
        )
        self.assertEqual(boundary_args.discovery_rejection_boundary_warmup_epochs, 1)
        self.assertEqual(boundary_args.discovery_rejection_boundary_ramp_epochs, 2)
        self.assertEqual(boundary_args.discovery_rejection_boundary_stop_epoch, 4)

    def test_knn_boundary_can_use_candidate_gate_on_mixed_pool(self):
        defaults = parse_args(["train_student"])
        self.assertFalse(defaults.discovery_feature_candidate_gating)
        self.assertFalse(defaults.discovery_cross_view_gating)
        self.assertEqual(defaults.discovery_knn_warmup_epochs, 0)
        self.assertEqual(defaults.discovery_knn_ramp_epochs, 0)
        self.assertFalse(defaults.discovery_knn_soft_weighting)
        args = parse_args(
            [
                "train_student",
                "--discovery-pool-mode", "mixed",
                "--discovery-feature-candidate-gating",
                "--discovery-cross-view-gating",
                "--alpha-discovery-knn-boundary", "0.1",
                "--discovery-knn-warmup-epochs", "2",
                "--discovery-knn-ramp-epochs", "2",
            ]
        )
        self.assertEqual(args.discovery_pool_mode, "mixed")
        self.assertTrue(args.discovery_feature_candidate_gating)
        self.assertTrue(args.discovery_cross_view_gating)
        self.assertAlmostEqual(args.alpha_discovery_knn_boundary, 0.1)
        self.assertEqual(args.discovery_knn_warmup_epochs, 2)
        self.assertEqual(args.discovery_knn_ramp_epochs, 2)

        soft_args = parse_args(
            [
                "train_student",
                "--dataset",
                "toy",
                "--discovery-knn-soft-weighting",
            ]
        )
        self.assertTrue(soft_args.discovery_knn_soft_weighting)

    def test_selective_discovery_weight_schedule(self):
        self.assertEqual(scheduled_weight(0, warmup_epochs=1, ramp_epochs=2), 0.0)
        self.assertAlmostEqual(scheduled_weight(1, warmup_epochs=1, ramp_epochs=2), 0.5)
        self.assertEqual(scheduled_weight(2, warmup_epochs=1, ramp_epochs=2), 1.0)
        self.assertEqual(scheduled_weight(1, warmup_epochs=1, ramp_epochs=0), 1.0)

    def test_weight_schedule_can_stop_after_a_one_based_epoch(self):
        self.assertEqual(
            scheduled_weight(0, warmup_epochs=1, ramp_epochs=1, stop_epoch=2),
            0.0,
        )
        self.assertEqual(
            scheduled_weight(1, warmup_epochs=1, ramp_epochs=1, stop_epoch=2),
            1.0,
        )
        self.assertEqual(
            scheduled_weight(2, warmup_epochs=1, ramp_epochs=1, stop_epoch=2),
            0.0,
        )
        self.assertEqual(
            scheduled_weight(4, warmup_epochs=0, ramp_epochs=0, stop_epoch=0),
            1.0,
        )

    def test_rejection_ce_decay_schedule_preserves_static_default(self):
        self.assertEqual(scheduled_decay_scale(0), 1.0)
        self.assertEqual(scheduled_decay_scale(4, start_epoch=0, decay_epochs=3, final_scale=0.25), 1.0)

    def test_rejection_ce_decay_schedule_reaches_final_scale(self):
        self.assertEqual(
            scheduled_decay_scale(0, start_epoch=2, decay_epochs=3, final_scale=0.25),
            1.0,
        )
        self.assertAlmostEqual(
            scheduled_decay_scale(1, start_epoch=2, decay_epochs=3, final_scale=0.25),
            0.75,
        )
        self.assertAlmostEqual(
            scheduled_decay_scale(2, start_epoch=2, decay_epochs=3, final_scale=0.25),
            0.5,
        )
        self.assertAlmostEqual(
            scheduled_decay_scale(3, start_epoch=2, decay_epochs=3, final_scale=0.25),
            0.25,
        )
        self.assertAlmostEqual(
            scheduled_decay_scale(8, start_epoch=2, decay_epochs=3, final_scale=0.25),
            0.25,
        )

    def test_uncertainty_separation_weight_schedule(self):
        self.assertEqual(scheduled_weight(0, warmup_epochs=1, ramp_epochs=2), 0.0)
        self.assertAlmostEqual(scheduled_weight(1, warmup_epochs=1, ramp_epochs=2), 0.5)
        self.assertEqual(scheduled_weight(2, warmup_epochs=1, ramp_epochs=2), 1.0)

    def test_nnpu_weight_schedule(self):
        self.assertEqual(scheduled_weight(0, warmup_epochs=1, ramp_epochs=2), 0.0)
        self.assertAlmostEqual(scheduled_weight(1, warmup_epochs=1, ramp_epochs=2), 0.5)
        self.assertEqual(scheduled_weight(2, warmup_epochs=1, ramp_epochs=2), 1.0)

    def test_discovery_uniform_weight_schedule(self):
        self.assertEqual(scheduled_weight(0, warmup_epochs=1, ramp_epochs=2), 0.0)
        self.assertAlmostEqual(scheduled_weight(1, warmup_epochs=1, ramp_epochs=2), 0.5)
        self.assertEqual(scheduled_weight(2, warmup_epochs=1, ramp_epochs=2), 1.0)


class OutlierTransformTest(unittest.TestCase):
    def test_cifar10_outlier_transform_uses_cifar10_statistics(self):
        transform = build_transforms(64, train=False, profile="cifar", cifar_stats="cifar10")
        normalize = transform.transforms[-1]
        self.assertEqual(tuple(normalize.mean), (0.4914, 0.4822, 0.4465))
        self.assertEqual(tuple(normalize.std), (0.247, 0.2435, 0.2616))

    def test_cifar100_transform_keeps_cifar100_statistics(self):
        transform = build_transforms(64, train=False, profile="cifar")
        normalize = transform.transforms[-1]
        self.assertEqual(tuple(normalize.mean), (0.5071, 0.4867, 0.4408))
        self.assertEqual(tuple(normalize.std), (0.2675, 0.2565, 0.2761))

    def test_cifar_randaugment_is_opt_in_and_validation_is_unchanged(self):
        train_default = build_transforms(64, train=True, profile="cifar")
        train_augmented = build_transforms(
            64,
            train=True,
            profile="cifar",
            cifar_randaugment_ops=2,
            cifar_randaugment_magnitude=9,
        )
        validation_default = build_transforms(64, train=False, profile="cifar")
        validation_with_option = build_transforms(
            64,
            train=False,
            profile="cifar",
            cifar_randaugment_ops=2,
            cifar_randaugment_magnitude=9,
        )
        self.assertFalse(any(type(op).__name__ == "RandAugment" for op in train_default.transforms))
        self.assertTrue(any(type(op).__name__ == "RandAugment" for op in train_augmented.transforms))
        self.assertEqual(
            [type(op).__name__ for op in validation_default.transforms],
            [type(op).__name__ for op in validation_with_option.transforms],
        )

    def test_cifar_randaugment_rejects_invalid_settings(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            build_transforms(64, train=True, profile="cifar", cifar_randaugment_ops=-1)
        with self.assertRaisesRegex(ValueError, r"\[0, 31\]"):
            build_transforms(64, train=True, profile="cifar", cifar_randaugment_magnitude=32)


class LossBehaviorTest(unittest.TestCase):
    def test_mixup_classification_loss_matches_convex_soft_target(self):
        logits = torch.tensor([[2.0, -0.5], [-0.3, 1.1]], requires_grad=True)
        labels_a = torch.tensor([0, 1])
        labels_b = torch.tensor([1, 0])
        coefficient = 0.7
        actual = mixup_classification_loss(logits, labels_a, labels_b, coefficient)
        expected = (
            coefficient * F.cross_entropy(logits, labels_a)
            + (1.0 - coefficient) * F.cross_entropy(logits, labels_b)
        )
        self.assertTrue(torch.allclose(actual, expected))
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_mixup_confidence_uncertainty_uses_expected_true_class_confidence(self):
        logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        labels_a = torch.tensor([0, 0])
        labels_b = torch.tensor([1, 1])
        coefficient = 0.25
        uncertainty = torch.tensor([0.6, 0.6], requires_grad=True)
        probabilities = logits.softmax(dim=-1)
        target = 1.0 - (
            coefficient * probabilities[:, 0]
            + (1.0 - coefficient) * probabilities[:, 1]
        )
        expected = F.mse_loss(uncertainty, target)
        actual = mixup_confidence_uncertainty_loss(
            uncertainty, logits, labels_a, labels_b, coefficient
        )
        self.assertTrue(torch.allclose(actual, expected))
        actual.backward()
        self.assertTrue(torch.isfinite(uncertainty.grad).all().item())

    def test_mixup_losses_reject_invalid_coefficients(self):
        logits = torch.zeros(2, 3)
        labels = torch.tensor([0, 1])
        with self.assertRaises(ValueError):
            mixup_classification_loss(logits, labels, labels, float("nan"))
        with self.assertRaises(ValueError):
            mixup_confidence_uncertainty_loss(
                torch.zeros(2), logits, labels, labels, 1.1
            )

    def test_teacher_mixup_rejects_hard_label_auxiliary_objectives(self):
        with self.assertRaisesRegex(ValueError, "hard-label auxiliaries"):
            train_one_epoch_teacher(
                None, None, None, torch.device("cpu"),
                alpha_center=0.1, mixup_alpha=0.2,
            )

    def test_teacher_mixup_requires_confidence_uncertainty_target(self):
        with self.assertRaisesRegex(ValueError, "uncertainty-target-mode confidence"):
            train_one_epoch_teacher(
                None, None, None, torch.device("cpu"),
                uncertainty_target_mode="classification_error", mixup_alpha=0.2,
            )

    def test_teacher_mixup_executes_a_finite_known_only_training_step(self):
        class TinyTeacher(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.classifier = torch.nn.Linear(3, 3)
                self.uncertainty_head = torch.nn.Linear(3, 1)
                self.dropout_p = 0.0

            def forward(self, images):
                features = images.mean(dim=(2, 3))
                return {
                    "features": features,
                    "logits": self.classifier(features),
                    "uncertainty": torch.sigmoid(
                        self.uncertainty_head(features)
                    ).squeeze(-1),
                    "rejection_logits": None,
                    "rejection_features": None,
                    "structure_features": None,
                }

        model = TinyTeacher()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        batch = (
            torch.rand(4, 3, 4, 4),
            torch.tensor([0, 1, 2, 0]),
            torch.tensor([0, 1, 2, 0]),
            torch.ones(4, dtype=torch.bool),
            torch.arange(4),
        )
        stats = train_one_epoch_teacher(
            model,
            [batch],
            optimizer,
            torch.device("cpu"),
            alpha_unc=0.1,
            mixup_alpha=0.2,
            mixup_numpy_rng=np.random.default_rng(21),
            mixup_torch_generator=torch.Generator().manual_seed(22),
        )
        self.assertTrue(math.isfinite(stats["ce"]))
        self.assertTrue(math.isfinite(stats["unc"]))

    def test_episode_pseudonovel_mask_holds_out_complete_known_classes(self):
        torch.manual_seed(123)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        mask, held_out = sample_episode_pseudo_novel_mask(labels, 0.5)
        self.assertEqual(mask.dtype, torch.bool)
        self.assertGreaterEqual(held_out.numel(), 1)
        self.assertLess(held_out.numel(), 4)
        self.assertTrue(torch.equal(torch.unique(labels[mask]), torch.sort(held_out).values))
        self.assertFalse(torch.isin(labels[~mask], held_out).any().item())

    def test_episode_pseudonovel_rejection_loss_only_updates_query_rows(self):
        logits = torch.tensor(
            [[3.0, -1.0, 0.0], [-1.0, 3.0, 0.0], [0.0, -1.0, 3.0]],
            requires_grad=True,
        )
        uncertainty = torch.tensor([0.1, 0.2, 0.3], requires_grad=True)
        mask = torch.tensor([False, True, True])
        loss = episode_pseudo_novel_rejection_loss(logits, uncertainty, mask)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(torch.allclose(logits.grad[0], torch.zeros_like(logits.grad[0])))
        self.assertGreater(float(logits.grad[1:].abs().sum()), 0.0)
        self.assertEqual(float(uncertainty.grad[0]), 0.0)
        self.assertGreater(float(uncertainty.grad[1:].abs().sum()), 0.0)

    def test_episode_pseudonovel_mask_rejects_invalid_fraction(self):
        labels = torch.tensor([0, 1])
        with self.assertRaises(ValueError):
            sample_episode_pseudo_novel_mask(labels, 0.0)
        with self.assertRaises(ValueError):
            sample_episode_pseudo_novel_mask(labels, 1.0)

    def test_episode_pseudonovel_mask_explicit_generator_is_reproducible(self):
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        first_generator = torch.Generator(device="cpu").manual_seed(3407)
        second_generator = torch.Generator(device="cpu").manual_seed(3407)
        first_mask, first_classes = sample_episode_pseudo_novel_mask(
            labels, 0.5, generator=first_generator
        )
        second_mask, second_classes = sample_episode_pseudo_novel_mask(
            labels, 0.5, generator=second_generator
        )
        self.assertTrue(torch.equal(first_mask, second_mask))
        self.assertTrue(torch.equal(first_classes, second_classes))

    def test_confidence_gated_relational_kd_uses_confident_examples_and_gradients(self):
        student = torch.randn(8, 5, requires_grad=True)
        teacher = torch.randn(8, 7, requires_grad=True)
        logits = torch.tensor(
            [[8.0, 0.0], [7.0, 0.0], [6.0, 0.0], [5.0, 0.0],
             [4.0, 0.0], [3.0, 0.0], [2.0, 0.0], [0.1, 0.0]],
            requires_grad=True,
        )
        loss, gate_fraction = confidence_gated_relational_distance_distillation_loss(
            student, teacher, logits, drop_quantile=0.25
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(gate_fraction), 0.75, places=6)
        loss.backward()
        self.assertGreater(float(student.grad.norm()), 0.0)
        self.assertIsNone(teacher.grad)
        self.assertIsNone(logits.grad)

    def test_confidence_gated_relational_kd_keeps_two_for_tied_confidence(self):
        student = torch.randn(4, 5, requires_grad=True)
        teacher = torch.randn(4, 7)
        logits = torch.zeros(4, 3)
        loss, gate_fraction = confidence_gated_relational_distance_distillation_loss(
            student, teacher, logits, drop_quantile=0.75
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(gate_fraction), 1.0, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())

    def test_confidence_gated_relational_kd_validates_quantile(self):
        with self.assertRaisesRegex(ValueError, "drop_quantile"):
            confidence_gated_relational_distance_distillation_loss(
                torch.randn(4, 5), torch.randn(4, 5), torch.randn(4, 3), 1.0
            )

    def test_relational_distance_distillation_matches_batch_geometry(self):
        torch.manual_seed(7)
        student = torch.randn(6, 5, requires_grad=True)
        teacher = torch.randn(6, 9, requires_grad=True)

        loss = relational_distance_distillation_loss(student, teacher)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0.0)
        loss.backward()

        self.assertIsNotNone(student.grad)
        self.assertGreater(float(student.grad.norm()), 0.0)
        self.assertIsNone(teacher.grad)

    def test_relational_distance_distillation_is_zero_for_singleton_batch(self):
        student = torch.randn(1, 5, requires_grad=True)
        teacher = torch.randn(1, 9, requires_grad=True)

        loss = relational_distance_distillation_loss(student, teacher)
        self.assertEqual(loss.detach().item(), 0.0)
        loss.backward()

        self.assertIsNotNone(student.grad)
        self.assertEqual(float(student.grad.norm()), 0.0)
        self.assertIsNone(teacher.grad)

    def test_relational_distance_distillation_rejects_invalid_shapes(self):
        with self.assertRaises(ValueError):
            relational_distance_distillation_loss(torch.zeros(2, 3, 4), torch.zeros(2, 5))
        with self.assertRaises(ValueError):
            relational_distance_distillation_loss(torch.zeros(2, 3), torch.zeros(3, 5))

    def test_discovery_view_loss_requires_its_explicit_weight(self):
        first = torch.randn(4, 8, requires_grad=True)
        second = torch.randn(4, 8, requires_grad=True)
        disabled = weighted_discovery_view_loss(first, second, alpha=0.0)
        self.assertEqual(float(disabled), 0.0)
        enabled = weighted_discovery_view_loss(first, second, alpha=0.1)
        self.assertGreater(float(enabled), 0.0)
        enabled.backward()
        self.assertIsNotNone(first.grad)

    def test_angular_margin_loss_is_finite_and_has_gradient(self):
        features = torch.randn(6, 4, requires_grad=True)
        weights = torch.randn(3, 4, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 0, 1, 2])
        loss = angular_margin_loss(features, labels, weights, margin=0.2, scale=16.0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(features.grad)
        self.assertIsNotNone(weights.grad)

    def test_angular_margin_loss_supports_a_correct_sample_mask(self):
        features = torch.randn(6, 4, requires_grad=True)
        weights = torch.randn(3, 4, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 0, 1, 2])
        mask = torch.tensor([True, False, True, False, True, False])
        loss = angular_margin_loss(
            features,
            labels,
            weights,
            margin=0.2,
            scale=16.0,
            sample_mask=mask,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(features.grad)
        self.assertIsNotNone(weights.grad)


class UncertaintyKDTargetTest(unittest.TestCase):
    def test_mc_uncertainty_can_keep_deterministic_kd_logits_and_rng_isolated(self):
        class DummyTeacher(torch.nn.Module):
            def forward(self, images):
                return {
                    "logits": torch.full((images.size(0), 3), 2.0),
                    "uncertainty": torch.full((images.size(0),), 0.25),
                }

            def mc_predict(self, images, mc_samples=4):
                torch.rand(5)  # Must not perturb the student/data RNG stream.
                return {
                    "mean_logits": torch.full((images.size(0), 3), 7.0),
                    "epistemic": torch.full((images.size(0),), 0.4),
                    "predictive_entropy": torch.full((images.size(0),), 0.8),
                }

        teacher = DummyTeacher()
        images = torch.randn(2, 4)
        torch.manual_seed(1234)
        expected_next = torch.rand(1)
        torch.manual_seed(1234)
        _, logits, uncertainty = teacher_kd_uncertainty(
            teacher, images, source="mc_epistemic", mc_samples=4,
            logits_source="deterministic",
        )
        actual_next = torch.rand(1)
        self.assertTrue(torch.equal(logits, torch.full((2, 3), 2.0)))
        self.assertTrue(torch.allclose(uncertainty, torch.full((2,), 0.4 / torch.log(torch.tensor(3.0)))))
        self.assertTrue(torch.equal(actual_next, expected_next))

    def test_head_uncertainty_and_mc_mean_logits_are_independently_selectable(self):
        class DummyTeacher(torch.nn.Module):
            def forward(self, images):
                return {"logits": torch.ones(images.size(0), 3),
                        "uncertainty": torch.full((images.size(0),), 0.3)}

            def mc_predict(self, images, mc_samples=4):
                return {"mean_logits": torch.full((images.size(0), 3), 5.0)}

        _, logits, uncertainty = teacher_kd_uncertainty(
            DummyTeacher(), torch.randn(2, 4), source="head", mc_samples=2,
            logits_source="mc_mean",
        )
        self.assertTrue(torch.equal(logits, torch.full((2, 3), 5.0)))
        self.assertTrue(torch.equal(uncertainty, torch.full((2,), 0.3)))

    def test_teacher_uncertainty_distillation_uses_detached_target(self):
        student = torch.tensor([0.2, 0.8], requires_grad=True)
        teacher = torch.tensor([0.4, 0.6], requires_grad=True)
        loss = teacher_uncertainty_distillation_loss(student, teacher)
        self.assertAlmostEqual(loss.item(), 0.04, places=6)
        loss.backward()
        self.assertIsNotNone(student.grad)
        self.assertIsNone(teacher.grad)

    def test_teacher_uncertainty_distillation_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            teacher_uncertainty_distillation_loss(torch.zeros(2), torch.zeros(3))

    def test_mc_epistemic_target_is_normalized_and_uses_mean_logits(self):
        class DummyTeacher(torch.nn.Module):
            def forward(self, images):
                logits = torch.zeros(images.size(0), 4)
                return {
                    "logits": logits,
                    "uncertainty": torch.full((images.size(0),), 0.25),
                    "features": torch.zeros(images.size(0), 3),
                    "proj": torch.zeros(images.size(0), 2),
                }

            def mc_predict(self, images, mc_samples=4):
                self.last_samples = mc_samples
                return {
                    "mean_logits": torch.full((images.size(0), 4), 0.5),
                    "epistemic": torch.full((images.size(0),), 0.7),
                    "predictive_entropy": torch.full((images.size(0),), 1.2),
                }

        teacher = DummyTeacher()
        outputs, logits, uncertainty = teacher_kd_uncertainty(
            teacher, torch.randn(3, 2), source="mc_epistemic", mc_samples=5
        )
        self.assertEqual(outputs["logits"].shape, (3, 4))
        self.assertTrue(torch.allclose(logits, torch.full((3, 4), 0.5)))
        self.assertTrue(torch.all((uncertainty >= 0.0) & (uncertainty <= 1.0)))
        self.assertEqual(teacher.last_samples, 5)

    def test_mc_target_rejects_single_sample(self):
        class DummyTeacher(torch.nn.Module):
            def forward(self, images):
                return {
                    "logits": torch.zeros(images.size(0), 2),
                    "uncertainty": torch.zeros(images.size(0)),
                }

        with self.assertRaises(ValueError):
            teacher_kd_uncertainty(
                DummyTeacher(), torch.randn(2, 1), source="mc_epistemic", mc_samples=1
            )

    def test_prototype_repulsion_loss_is_finite_and_has_gradient(self):
        prototypes = torch.tensor(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], requires_grad=True
        )
        loss = prototype_repulsion_loss(prototypes, similarity_margin=0.5)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)
        self.assertIsNotNone(prototypes.grad)

    def test_openmax_score_is_finite_and_increases_for_far_features(self):
        stats = {
            "means": np.array([[0.0, 0.0], [3.0, 3.0]], dtype=np.float32),
            "weibull_shapes": np.array([2.0, 2.0], dtype=np.float32),
            "weibull_locations": np.array([0.0, 0.0], dtype=np.float32),
            "weibull_scales": np.array([1.0, 1.0], dtype=np.float32),
        }
        near = compute_openmax_score(np.array([[0.1, 0.1]], dtype=np.float32), stats)
        far = compute_openmax_score(np.array([[10.0, 10.0]], dtype=np.float32), stats)
        self.assertTrue(np.isfinite(near).all())
        self.assertTrue(np.isfinite(far).all())
        self.assertGreater(float(far[0]), float(near[0]))

    def test_proxy_anchor_loss_is_finite_and_has_gradient(self):
        features = torch.randn(8, 4, requires_grad=True)
        proxies = torch.randn(4, 4, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
        loss = proxy_anchor_loss(features, labels, proxies)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_hard_proxy_margin_loss_is_finite_and_has_gradient(self):
        features = torch.randn(8, 16, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
        proxies = torch.randn(4, 16, requires_grad=True)
        loss = hard_proxy_margin_loss(features, labels, proxies, margin=0.2)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(loss.item(), 0.0)
        loss.backward()
        self.assertIsNotNone(features.grad)
        self.assertIsNotNone(proxies.grad)
        self.assertIsNotNone(features.grad)
        self.assertIsNotNone(proxies.grad)

    def test_reciprocal_point_loss_and_score_are_finite_and_differentiable(self):
        known = torch.randn(6, 4, requires_grad=True)
        unknown = torch.randn(5, 4, requires_grad=True)
        prototypes = torch.randn(3, 4, requires_grad=True)
        points = torch.nn.Parameter(torch.randn(2, 4))
        loss = reciprocal_point_loss(known, unknown, prototypes, points)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(points.grad)
        scores = compute_reciprocal_score(
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            np.array([[1.0, 0.0]], dtype=np.float32),
        )
        self.assertTrue(np.allclose(scores, [1.0, 0.0]))

    def test_known_pseudo_label_consistency_uses_only_selected_samples(self):
        first = torch.tensor(
            [[4.0, 0.0], [0.0, 4.0]], requires_grad=True
        )
        second = torch.tensor(
            [[3.0, 0.0], [0.0, 3.0]], requires_grad=True
        )
        labels = torch.tensor([0, 1])
        selected = torch.tensor([True, False])
        loss = known_pseudo_label_consistency_loss(first, second, labels, selected)
        expected = 0.5 * (
            torch.nn.functional.cross_entropy(first[:1], labels[:1])
            + torch.nn.functional.cross_entropy(second[:1], labels[:1])
        )
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)
        loss.backward()
        self.assertIsNotNone(first.grad)
        self.assertIsNotNone(second.grad)
        self.assertTrue(torch.allclose(first.grad[1], torch.zeros_like(first.grad[1])))
        self.assertTrue(torch.allclose(second.grad[1], torch.zeros_like(second.grad[1])))

    def test_uncertainty_weights_can_be_clipped(self):
        values = uncertainty_weights(
            torch.tensor([0.0, 2.0]),
            uncertainty_weight_min=0.5,
            uncertainty_weight_max=0.75,
        )
        self.assertTrue(torch.allclose(values, torch.tensor([0.75, 0.5])))

    def test_energy_margin_loss_is_finite_and_has_gradient(self):
        known = torch.tensor([[3.0, 0.0], [2.0, 0.0]], requires_grad=True)
        outlier = torch.tensor([[0.0, 0.0], [0.0, 0.0]], requires_grad=True)

        loss = energy_margin_loss(known, outlier, margin=1.0)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(known.grad)

    def test_vos_virtual_outliers_are_finite_and_outside_known_proxy_cone(self):
        torch.manual_seed(7)
        features = torch.tensor(
            [[2.0, 0.0], [0.0, 2.0]], requires_grad=True
        )
        labels = torch.tensor([0, 1])
        proxies = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
        virtual = synthesize_virtual_outliers(
            features, labels, proxies, tail_scale=2.0, noise_scale=0.0
        )
        self.assertEqual(tuple(virtual.shape), tuple(features.shape))
        self.assertTrue(torch.isfinite(virtual).all())
        cosine = torch.nn.functional.cosine_similarity(
            virtual.detach(), proxies.detach()[labels], dim=-1
        )
        self.assertTrue(torch.all(cosine < 0.8))
        virtual.sum().backward()
        self.assertIsNotNone(features.grad)
        self.assertIsNotNone(proxies.grad)

    def test_gaussian_vos_uses_class_statistics_and_keeps_shape(self):
        torch.manual_seed(11)
        labels = torch.tensor([0, 1, 0, 1])
        means = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        variances = torch.tensor([[0.25, 0.25], [0.04, 0.04]])
        virtual = synthesize_gaussian_virtual_outliers(
            labels, means, variances, tail_scale=2.0
        )
        self.assertEqual(tuple(virtual.shape), (4, 2))
        self.assertTrue(torch.isfinite(virtual).all())
        self.assertGreater(torch.norm(virtual[1] - means[1]).item(), 0.0)

    def test_interclass_virtual_outliers_use_different_class_partners(self):
        torch.manual_seed(13)
        features = torch.tensor(
            [[2.0, 0.0], [1.8, 0.2], [0.0, 2.0], [0.2, 1.8]],
            requires_grad=True,
        )
        labels = torch.tensor([0, 0, 1, 1])
        virtual = synthesize_interclass_virtual_outliers(
            features, labels, mix_low=0.45, mix_high=0.55
        )
        self.assertEqual(tuple(virtual.shape), tuple(features.shape))
        self.assertTrue(torch.isfinite(virtual).all())
        # A different-class mixture must move away from the source class
        # direction; it should not reproduce the original feature exactly.
        source_cosine = F.cosine_similarity(virtual, features.detach(), dim=-1)
        self.assertTrue(torch.all(source_cosine < 0.999))
        self.assertFalse(virtual.requires_grad)
        self.assertIsNone(features.grad)

    def test_interclass_virtual_outliers_can_opt_into_source_gradient_for_legacy_ablation(self):
        torch.manual_seed(13)
        features = torch.tensor(
            [[2.0, 0.0], [1.8, 0.2], [0.0, 2.0], [0.2, 1.8]],
            requires_grad=True,
        )
        labels = torch.tensor([0, 0, 1, 1])
        virtual = synthesize_interclass_virtual_outliers(
            features, labels, mix_low=0.45, mix_high=0.55, detach_source=False
        )
        virtual.sum().backward()
        self.assertIsNotNone(features.grad)

    def test_vos_source_detach_only_removes_virtual_construction_gradient(self):
        labels = torch.tensor([0, 0, 1, 1])
        for detach_source, expect_virtual_gradient in ((True, False), (False, True)):
            torch.manual_seed(17)
            features = torch.tensor(
                [[2.0, 0.1], [1.8, 0.2], [0.1, 2.0], [0.2, 1.8]],
                requires_grad=True,
            )
            classifier = torch.nn.Linear(2, 3, bias=False)
            virtual = synthesize_interclass_virtual_outliers(
                features,
                labels,
                mix_low=0.45,
                mix_high=0.55,
                detach_source=detach_source,
            )
            virtual_loss = weighted_energy_margin_loss(
                classifier(features).detach(),
                classifier(virtual),
                margin=100.0,
            )
            virtual_gradient = torch.autograd.grad(
                virtual_loss, features, allow_unused=True
            )[0]
            has_virtual_gradient = (
                virtual_gradient is not None
                and torch.linalg.vector_norm(virtual_gradient).item() > 0.0
            )
            self.assertEqual(has_virtual_gradient, expect_virtual_gradient)

            # The full energy-margin objective still has a real-known branch;
            # detaching virtual-source construction does not sever this path.
            features.grad = None
            full_loss = weighted_energy_margin_loss(
                classifier(features), classifier(virtual.detach()), margin=100.0
            )
            full_loss.backward()
            self.assertIsNotNone(features.grad)
            self.assertGreater(torch.linalg.vector_norm(features.grad).item(), 0.0)

    def test_interclass_nearest_class_pairing_is_finite(self):
        features = torch.tensor(
            [[2.0, 0.0], [1.8, 0.2], [1.4, 1.4], [0.0, 2.0], [0.2, 1.8]],
            requires_grad=True,
        )
        labels = torch.tensor([0, 0, 1, 2, 2])
        virtual = synthesize_interclass_virtual_outliers(
            features, labels, mix_low=0.45, mix_high=0.55,
            partner_strategy="nearest_class",
        )
        self.assertEqual(tuple(virtual.shape), tuple(features.shape))
        self.assertTrue(torch.isfinite(virtual).all())
        self.assertFalse(virtual.requires_grad)
        self.assertIsNone(features.grad)

    def test_interclass_pairing_rejects_invalid_strategy(self):
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        labels = torch.tensor([0, 1])
        with self.assertRaises(ValueError):
            synthesize_interclass_virtual_outliers(
                features, labels, partner_strategy="invalid"
            )

    def test_weighted_energy_margin_loss_has_per_sample_behavior(self):
        known = torch.tensor([[3.0, 0.0], [2.0, 0.0]], requires_grad=True)
        outlier = torch.tensor([[0.0, 0.0], [1.0, 0.0]], requires_grad=True)
        per_sample = per_sample_energy_margin_loss(known, outlier, margin=1.0)
        weighted = weighted_energy_margin_loss(
            known,
            outlier,
            outlier_weight=torch.tensor([1.0, 0.0]),
            margin=1.0,
        )

        self.assertEqual(per_sample.numel(), 2)
        self.assertAlmostEqual(weighted.item(), per_sample[0].item(), places=6)
        weighted.backward()
        self.assertIsNotNone(outlier.grad)

    def test_weighted_unknown_bce_respects_boundary_selection(self):
        values = torch.tensor([0.1, 0.9, 0.2], requires_grad=True)
        weights = torch.tensor([1.0, 0.0, 0.0])
        selected = weighted_unknown_bce(values, weights)
        expected = F.binary_cross_entropy(values[:1], torch.ones(1))
        self.assertTrue(torch.allclose(selected, expected))
        selected.backward()
        self.assertNotEqual(float(values.grad[0].abs()), 0.0)
        self.assertEqual(float(values.grad[1].abs()), 0.0)
        self.assertEqual(float(values.grad[2].abs()), 0.0)

    def test_weighted_losses_return_zero_for_zero_weights(self):
        logits = torch.zeros(2, 3, requires_grad=True)
        uncertainty = torch.zeros(2, requires_grad=True)
        loss = discovery_unknown_loss(
            logits,
            uncertainty,
            sample_weight=torch.zeros(2),
        )
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(torch.isfinite(loss))

    def test_unknown_feature_margin_pushes_features_from_known_prototypes(self):
        features = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0]], requires_grad=True
        )
        prototypes = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        loss = unknown_feature_margin_loss(features, prototypes, similarity_margin=0.2)
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(features.grad)

        far_features = torch.tensor([[-1.0, -1.0], [-1.0, -1.0]])
        far_loss = unknown_feature_margin_loss(far_features, prototypes, similarity_margin=0.2)
        self.assertAlmostEqual(far_loss.item(), 0.0, places=6)

    def test_unknown_feature_margin_detaches_selection_weights(self):
        features = torch.tensor([[1.0, 0.1]], requires_grad=True)
        prototypes = torch.tensor([[1.0, 0.0]])
        sample_weight = torch.tensor([0.7], requires_grad=True)
        loss = unknown_feature_margin_loss(
            features,
            prototypes,
            similarity_margin=0.2,
            sample_weight=sample_weight,
        )
        loss.backward()
        self.assertIsNotNone(features.grad)
        self.assertIsNone(sample_weight.grad)

    def test_pu_unknown_feature_margin_corrects_known_contamination(self):
        known = torch.tensor([[1.0, 0.0], [1.0, 0.0]], requires_grad=True)
        mixed = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], requires_grad=True)
        prototypes = torch.tensor([[1.0, 0.0]])
        loss = pu_unknown_feature_margin_loss(
            known,
            mixed,
            prototypes,
            known_prior=0.5,
            similarity_margin=0.2,
        )
        self.assertAlmostEqual(loss.item(), 0.0, places=6)
        loss.backward()
        self.assertIsNotNone(mixed.grad)
        self.assertIsNone(known.grad)

        active_mixed = torch.tensor([[0.8, 0.6]], requires_grad=True)
        active_loss = pu_unknown_feature_margin_loss(
            known.detach(),
            active_mixed,
            prototypes,
            known_prior=0.2,
            similarity_margin=0.2,
        )
        self.assertGreater(active_loss.item(), 0.0)
        active_loss.backward()
        self.assertGreater(active_mixed.grad.norm().item(), 0.0)

    def test_objectosphere_loss_pushes_unknown_norm_down_and_has_gradients(self):
        known = torch.tensor([[2.0, 0.0], [0.0, 2.0]], requires_grad=True)
        unknown = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
        loss = objectosphere_loss(known, unknown, known_radius=2.0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(unknown.grad)
        self.assertGreater(unknown.grad.norm().item(), 0.0)

    def test_uncertainty_separation_loss_has_known_unknown_direction(self):
        known = torch.tensor([0.1, 0.2], requires_grad=True)
        unknown = torch.tensor([0.8, 0.9], requires_grad=True)
        loss = uncertainty_separation_loss(known, unknown)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(known.grad.mean().item(), 0.0)
        self.assertLess(unknown.grad.mean().item(), 0.0)

    def test_nnpu_known_uncertainty_loss_is_finite_nonnegative_and_differentiable(self):
        known_uncertainty = torch.tensor([0.1, 0.25, 0.2], requires_grad=True)
        unlabeled_uncertainty = torch.tensor([0.35, 0.75, 0.6], requires_grad=True)
        loss = nnpu_known_uncertainty_loss(
            known_uncertainty, unlabeled_uncertainty, known_prior=0.2
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(loss.item(), 0.0)
        loss.backward()
        self.assertIsNotNone(known_uncertainty.grad)
        self.assertIsNotNone(unlabeled_uncertainty.grad)
        self.assertTrue(torch.isfinite(known_uncertainty.grad).all())
        self.assertTrue(torch.isfinite(unlabeled_uncertainty.grad).all())

    def test_uncertainty_pu_detached_features_isolate_backbone_gradient(self):
        class TinyUncertaintyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(3, 1)

            def rejection_forward(self, features):
                return features, None, torch.sigmoid(self.head(features)).squeeze(-1)

        model = TinyUncertaintyModel()
        known_features = torch.randn(4, 3, requires_grad=True)
        unlabeled_features_a = torch.randn(4, 3, requires_grad=True)
        unlabeled_features_b = torch.randn(4, 3, requires_grad=True)
        known_output = {
            "features": known_features,
            "uncertainty": model.rejection_forward(known_features)[2],
        }
        unlabeled_outputs = tuple(
            {
                "features": features,
                "uncertainty": model.rejection_forward(features)[2],
            }
            for features in (unlabeled_features_a, unlabeled_features_b)
        )
        known_u, unlabeled_u = uncertainty_pu_predictions(
            model, known_output, unlabeled_outputs, detach_features=True
        )
        nnpu_known_uncertainty_loss(known_u, unlabeled_u, known_prior=0.2).backward()
        self.assertIsNone(known_features.grad)
        self.assertIsNone(unlabeled_features_a.grad)
        self.assertIsNone(unlabeled_features_b.grad)
        self.assertIsNotNone(model.head.weight.grad)

    def test_nnpu_known_uncertainty_loss_rejects_invalid_prior(self):
        with self.assertRaises(ValueError):
            nnpu_known_uncertainty_loss(torch.tensor([0.2]), torch.tensor([0.4]), 1.0)

    def test_nnpu_corrected_risk_matches_known_positive_mixed_pool_decomposition(self):
        known_uncertainty = torch.tensor([0.2, 0.4], requires_grad=True)
        unlabeled_uncertainty = torch.tensor([0.3, 0.7], requires_grad=True)
        prior = 0.25
        known_u = known_uncertainty.clamp(1e-6, 1.0 - 1e-6)
        unlabeled_u = unlabeled_uncertainty.clamp(1e-6, 1.0 - 1e-6)
        known_logit = torch.log1p(-known_u) - torch.log(known_u)
        unlabeled_logit = torch.log1p(-unlabeled_u) - torch.log(unlabeled_u)
        expected = (
            prior * F.softplus(-known_logit).mean()
            + F.softplus(unlabeled_logit).mean()
            - prior * F.softplus(known_logit).mean()
        )
        actual = nnpu_known_uncertainty_loss(
            known_uncertainty,
            unlabeled_uncertainty,
            known_prior=prior,
            risk_mode="nu_corrected",
        )
        self.assertTrue(torch.allclose(actual, expected))

    def test_uncertainty_nnpu_risk_aliases_are_equal_after_formula_audit(self):
        known_uncertainty = torch.tensor([0.08, 0.22, 0.41])
        unlabeled_uncertainty = torch.tensor([0.31, 0.67, 0.84])
        legacy = nnpu_known_uncertainty_loss(
            known_uncertainty,
            unlabeled_uncertainty,
            known_prior=0.2,
            risk_mode="legacy",
        )
        corrected = nnpu_known_uncertainty_loss(
            known_uncertainty,
            unlabeled_uncertainty,
            known_prior=0.2,
            risk_mode="nu_corrected",
        )
        # Both names are retained for checkpoint/config compatibility.  Under
        # the documented known-positive label convention they now use the same
        # standard mixed-pool decomposition; the old opt-in branch was a sign
        # error and must not create a second training objective.
        self.assertTrue(torch.allclose(legacy, corrected))

    def test_nnpu_unlabeled_weight_all_ones_matches_unweighted_loss(self):
        known_uncertainty = torch.tensor([0.08, 0.22, 0.41])
        unlabeled_uncertainty = torch.tensor([0.31, 0.67, 0.84])
        unweighted = nnpu_known_uncertainty_loss(
            known_uncertainty,
            unlabeled_uncertainty,
            known_prior=0.2,
            risk_mode="nu_corrected",
        )
        weighted = nnpu_known_uncertainty_loss(
            known_uncertainty,
            unlabeled_uncertainty,
            known_prior=0.2,
            risk_mode="nu_corrected",
            unlabeled_weight=torch.ones_like(unlabeled_uncertainty),
        )
        self.assertTrue(torch.allclose(unweighted, weighted))

    def test_nnpu_unlabeled_weight_reweights_unlabeled_risk(self):
        known_uncertainty = torch.tensor([0.2, 0.3])
        unlabeled_uncertainty = torch.tensor([0.2, 0.8])
        balanced = nnpu_known_uncertainty_loss(
            known_uncertainty,
            unlabeled_uncertainty,
            known_prior=0.2,
            unlabeled_weight=torch.tensor([1.0, 1.0]),
        )
        emphasize_unknown_like = nnpu_known_uncertainty_loss(
            known_uncertainty,
            unlabeled_uncertainty,
            known_prior=0.2,
            unlabeled_weight=torch.tensor([0.1, 1.9]),
        )
        self.assertNotEqual(balanced.item(), emphasize_unknown_like.item())

    def test_nnpu_unlabeled_weight_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            nnpu_known_uncertainty_loss(
                torch.tensor([0.2, 0.3]),
                torch.tensor([0.4, 0.5]),
                known_prior=0.2,
                unlabeled_weight=torch.tensor([1.0, 1.0, 1.0]),
            )

    def test_nnpu_negative_risk_uses_gradient_correction_not_clamp(self):
        known_uncertainty = torch.tensor([0.001, 0.002], requires_grad=True)
        unlabeled_uncertainty = torch.tensor([0.998, 0.999], requires_grad=True)
        loss = nnpu_known_uncertainty_loss(
            known_uncertainty, unlabeled_uncertainty, known_prior=0.5
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        # Gradient ascent on estimated negative risk moves the negative-risk
        # estimate back toward zero; for novelty probability u this increases
        # d(loss)/du in this deliberately negative-risk example.
        self.assertGreater(unlabeled_uncertainty.grad.mean().item(), 0.0)

    def test_known_proportion_tracks_subset_and_mixed_pool_composition(self):
        class FlagDataset(torch.utils.data.Dataset):
            def __init__(self):
                self.flags = [1, 1, 0, 0]

            def __len__(self):
                return len(self.flags)

            def __getitem__(self, index):
                return torch.zeros(1), 0 if self.flags[index] else -1, 0, self.flags[index], index

        dataset = FlagDataset()
        self.assertAlmostEqual(known_proportion(dataset), 0.5)
        subset = torch.utils.data.Subset(dataset, [0, 1, 2])
        self.assertAlmostEqual(known_proportion(subset), 2.0 / 3.0)


class DiscoveryTrainingDispatchTest(unittest.TestCase):
    def test_relational_distillation_is_reported_when_enabled(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(3, 5)
                self.classifier = torch.nn.Linear(5, 2)
                self.projector = torch.nn.Linear(5, 4)
                self.uncertainty_head = torch.nn.Linear(5, 1)
                self.dropout_p = 0.0

            def forward(self, images, stochastic=False):
                features = self.encoder(images.mean(dim=(2, 3)))
                return {
                    "logits": self.classifier(features),
                    "features": features,
                    "proj": F.normalize(self.projector(features), dim=-1),
                    "uncertainty": torch.sigmoid(
                        self.uncertainty_head(features)
                    ).squeeze(-1),
                }

        torch.manual_seed(29)
        student = TinyModel()
        teacher = TinyModel()
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        images = torch.rand(4, 3, 8, 8)
        labels = torch.tensor([0, 1, 0, 1])
        loader = [
            (images, labels, labels, torch.ones(4, dtype=torch.bool), torch.arange(4))
        ]

        stats = train_one_epoch_student(
            student,
            teacher,
            loader,
            optimizer,
            torch.device("cpu"),
            alpha_kd=0.0,
            alpha_feat_kd=0.0,
            alpha_relational_kd=1.0,
            alpha_supcon=0.0,
            audit_loss_gradients=True,
        )

        self.assertTrue(math.isfinite(stats["relational_kd"]))
        self.assertGreater(stats["relational_kd"], 0.0)
        self.assertGreater(
            stats["gradient_audit_grad_norm_relational_kd_term"], 0.0
        )

    def test_rejection_relational_distillation_updates_rejection_branch(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(3, 5)
                self.classifier = torch.nn.Linear(5, 2)
                self.projector = torch.nn.Linear(5, 4)
                self.uncertainty_head = torch.nn.Linear(5, 1)
                self.rejection_encoder = torch.nn.Linear(3, 5)
                self.rejection_classifier = torch.nn.Linear(5, 2)
                self.dropout_p = 0.0

            def forward(self, images, stochastic=False):
                inputs = images.mean(dim=(2, 3))
                features = self.encoder(inputs)
                rejection_features = self.rejection_encoder(inputs)
                return {
                    "logits": self.classifier(features),
                    "features": features,
                    "proj": F.normalize(self.projector(features), dim=-1),
                    "uncertainty": torch.sigmoid(
                        self.uncertainty_head(features)
                    ).squeeze(-1),
                    "rejection_features": rejection_features,
                    "rejection_logits": self.rejection_classifier(rejection_features),
                }

        torch.manual_seed(31)
        student = TinyModel()
        teacher = TinyModel()
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        images = torch.rand(4, 3, 8, 8)
        labels = torch.tensor([0, 1, 0, 1])
        loader = [
            (images, labels, labels, torch.ones(4, dtype=torch.bool), torch.arange(4))
        ]

        stats = train_one_epoch_student(
            student,
            teacher,
            loader,
            optimizer,
            torch.device("cpu"),
            alpha_unc=0.0,
            alpha_kd=0.0,
            alpha_rejection_relational_kd=1.0,
            alpha_supcon=0.0,
            audit_loss_gradients=True,
        )

        self.assertTrue(math.isfinite(stats["rejection_relational_kd"]))
        self.assertGreater(stats["rejection_relational_kd"], 0.0)
        self.assertGreater(
            stats["gradient_audit_grad_norm_rejection_relational_kd_term"], 0.0
        )

    def test_rejection_gradient_conflict_projection_training_path(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(3, 5)
                self.classifier = torch.nn.Linear(5, 2)
                self.projector = torch.nn.Linear(5, 4)
                self.uncertainty_head = torch.nn.Linear(5, 1)
                self.rejection_encoder = torch.nn.Linear(3, 5)
                self.rejection_classifier = torch.nn.Linear(5, 2)
                self.independent_rejection_encoder_enabled = True
                self.dropout_p = 0.0

            def forward(self, images, stochastic=False):
                inputs = images.mean(dim=(2, 3))
                features = self.encoder(inputs)
                rejection_features = self.rejection_encoder(inputs)
                return {
                    "logits": self.classifier(features),
                    "features": features,
                    "proj": F.normalize(self.projector(features), dim=-1),
                    "uncertainty": torch.sigmoid(
                        self.uncertainty_head(features)
                    ).squeeze(-1),
                    "rejection_features": rejection_features,
                    "rejection_logits": self.rejection_classifier(rejection_features),
                }

        torch.manual_seed(37)
        student = TinyModel()
        teacher = TinyModel()
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        images = torch.rand(4, 3, 8, 8)
        labels = torch.tensor([0, 1, 0, 1])
        loader = [
            (images, labels, labels, torch.ones(4, dtype=torch.bool), torch.arange(4))
        ]
        stats = train_one_epoch_student(
            student,
            teacher,
            loader,
            optimizer,
            torch.device("cpu"),
            alpha_unc=0.0,
            alpha_kd=0.0,
            alpha_rejection_known_ce=1.0,
            alpha_rejection_relational_kd=1.0,
            alpha_supcon=0.0,
            rejection_gradient_conflict_mode="project_auxiliary",
        )
        self.assertEqual(stats["rejection_gradient_conflict_mode"], "project_auxiliary")
        self.assertGreaterEqual(stats["rejection_gradient_conflict_rate"], 0.0)
        self.assertTrue(math.isfinite(stats["rejection_gradient_conflict_projection_fraction"]))

        torch.manual_seed(38)
        componentwise_student = TinyModel()
        componentwise_teacher = TinyModel()
        componentwise_optimizer = torch.optim.SGD(
            componentwise_student.parameters(), lr=0.01
        )
        rejection_before = [
            parameter.detach().clone()
            for parameter in componentwise_student.rejection_encoder.parameters()
        ]
        componentwise_stats = train_one_epoch_student(
            componentwise_student,
            componentwise_teacher,
            loader,
            componentwise_optimizer,
            torch.device("cpu"),
            alpha_unc=0.0,
            alpha_kd=0.0,
            alpha_rejection_known_ce=1.0,
            alpha_rejection_relational_kd=1.0,
            alpha_supcon=0.0,
            rejection_gradient_conflict_mode="project_auxiliary_componentwise",
        )
        self.assertEqual(
            componentwise_stats["rejection_gradient_conflict_mode"],
            "project_auxiliary_componentwise",
        )
        self.assertEqual(
            componentwise_stats[
                "rejection_gradient_componentwise_active_terms_per_batch"
            ],
            1.0,
        )
        self.assertIn(
            "rejection_gradient_componentwise_relational_kd_conflict_rate",
            componentwise_stats,
        )
        self.assertTrue(
            any(
                not torch.equal(before, after)
                for before, after in zip(
                    rejection_before,
                    componentwise_student.rejection_encoder.parameters(),
                )
            )
        )

    def test_episode_pseudonovel_training_is_rejection_only_and_active(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(3, 5)
                self.classifier = torch.nn.Linear(5, 2)
                self.projector = torch.nn.Linear(5, 4)
                self.rejection_encoder = torch.nn.Linear(3, 5)
                self.rejection_classifier = torch.nn.Linear(5, 2)
                self.rejection_uncertainty_head = torch.nn.Linear(5, 1)
                self.uncertainty_head = torch.nn.Linear(5, 1)
                self.dropout_p = 0.0

            def forward(self, images, stochastic=False):
                inputs = images.mean(dim=(2, 3))
                features = self.encoder(inputs)
                rejection_features = self.rejection_encoder(inputs)
                return {
                    "logits": self.classifier(features),
                    "features": features,
                    "proj": F.normalize(self.projector(features), dim=-1),
                    "rejection_features": rejection_features,
                    "rejection_logits": self.rejection_classifier(rejection_features),
                    "uncertainty": torch.sigmoid(
                        self.rejection_uncertainty_head(rejection_features)
                    ).squeeze(-1),
                }

        torch.manual_seed(37)
        student = TinyModel()
        teacher = TinyModel()
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        images = torch.rand(8, 3, 8, 8)
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        loader = [
            (images, labels, labels, torch.ones(8, dtype=torch.bool), torch.arange(8))
        ]

        stats = train_one_epoch_student(
            student,
            teacher,
            loader,
            optimizer,
            torch.device("cpu"),
            alpha_unc=0.0,
            alpha_kd=0.0,
            alpha_rejection_known_ce=1.0,
            alpha_rejection_episode_pseudonovel=1.0,
            rejection_episode_holdout_fraction=0.5,
            alpha_supcon=0.0,
            audit_loss_gradients=True,
        )

        self.assertGreater(stats["rejection_episode_pseudonovel"], 0.0)
        self.assertGreater(stats["rejection_episode_pseudonovel_fraction"], 0.0)
        self.assertLess(stats["rejection_episode_pseudonovel_fraction"], 1.0)
        self.assertGreater(
            stats["gradient_audit_grad_norm_rejection_episode_pseudonovel_term"],
            0.0,
        )

    def test_uncertainty_separation_alone_consumes_discovery_batches(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.classifier = torch.nn.Linear(3, 2)
                self.uncertainty_head = torch.nn.Linear(3, 1)
                self.projector = torch.nn.Linear(3, 4)
                self.dropout_p = 0.0

            def forward(self, images, stochastic=False):
                features = images.mean(dim=(2, 3))
                logits = self.classifier(features)
                uncertainty = torch.sigmoid(self.uncertainty_head(features)).squeeze(-1)
                projection = torch.nn.functional.normalize(
                    self.projector(features), dim=-1
                )
                return {
                    "logits": logits,
                    "features": features,
                    "proj": projection,
                    "uncertainty": uncertainty,
                }

        torch.manual_seed(17)
        student = TinyModel()
        teacher = TinyModel()
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        known_images = torch.rand(2, 3, 8, 8)
        labels = torch.tensor([0, 1])
        known_loader = [
            (known_images, labels, labels, torch.ones(2, dtype=torch.bool), torch.arange(2))
        ]
        discovery_loader = [
            (torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8))
        ]

        stats = train_one_epoch_student(
            student,
            teacher,
            known_loader,
            optimizer,
            torch.device("cpu"),
            discovery_loader=discovery_loader,
            alpha_discovery_uncertainty_separation=0.1,
            alpha_discovery=0.0,
            alpha_discovery_unknown=0.0,
            alpha_discovery_energy=0.0,
            alpha_discovery_uniform=0.0,
            alpha_discovery_feature_margin=0.0,
            alpha_discovery_feature_separation=0.0,
            alpha_discovery_boundary=0.0,
            alpha_discovery_knn_boundary=0.0,
            alpha_discovery_selective_unknown=0.0,
            alpha_discovery_selective_energy=0.0,
            alpha_reciprocal=0.0,
            alpha_joint_discovery=0.0,
        )

        self.assertGreater(stats["discovery_uncertainty_separation"], 0.0)

    def test_rejection_feature_margin_is_active_without_separation_loss(self):
        class TinyRejectionModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.classifier = torch.nn.Linear(3, 2)
                self.rejection_projector = torch.nn.Linear(3, 3)
                self.rejection_classifier = torch.nn.Linear(3, 2)
                self.rejection_uncertainty_head = torch.nn.Linear(3, 1)
                self.projector = torch.nn.Linear(3, 4)
                self.dropout_p = 0.0

            def forward(self, images, stochastic=False):
                features = images.mean(dim=(2, 3))
                rejection_features = self.rejection_projector(features)
                return {
                    "logits": self.classifier(features),
                    "features": features,
                    "rejection_features": rejection_features,
                    "rejection_logits": self.rejection_classifier(rejection_features),
                    "proj": torch.nn.functional.normalize(self.projector(features), dim=-1),
                    "uncertainty": torch.sigmoid(
                        self.rejection_uncertainty_head(rejection_features)
                    ).squeeze(-1),
                }

            def rejection_forward(self, features):
                rejection_features = self.rejection_projector(features)
                return (
                    rejection_features,
                    self.rejection_classifier(rejection_features),
                    torch.sigmoid(
                        self.rejection_uncertainty_head(rejection_features)
                    ).squeeze(-1),
                )

        torch.manual_seed(29)
        student = TinyRejectionModel()
        teacher = TinyRejectionModel()
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        known_images = torch.rand(3, 3, 8, 8)
        labels = torch.tensor([0, 1, 0])
        known_loader = [
            (known_images, labels, labels, torch.ones(3, dtype=torch.bool), torch.arange(3))
        ]
        mixed_loader = [(torch.rand(3, 3, 8, 8), torch.rand(3, 3, 8, 8))]

        stats = train_one_epoch_student(
            student,
            teacher,
            known_loader,
            optimizer,
            torch.device("cpu"),
            discovery_loader=mixed_loader,
            discovery_pool_mode="mixed",
            alpha_discovery_rejection_feature_margin=0.1,
            discovery_rejection_feature_margin=0.0,
            alpha_discovery_rejection_feature_separation=0.0,
            alpha_discovery=0.0,
            alpha_discovery_unknown=0.0,
            alpha_discovery_energy=0.0,
            alpha_discovery_uniform=0.0,
            alpha_discovery_feature_margin=0.0,
            alpha_discovery_feature_separation=0.0,
            alpha_discovery_boundary=0.0,
            alpha_discovery_knn_boundary=0.0,
            alpha_discovery_uncertainty_separation=0.0,
            alpha_discovery_uncertainty_pu=0.0,
            alpha_discovery_selective_unknown=0.0,
            alpha_discovery_selective_energy=0.0,
            alpha_reciprocal=0.0,
            alpha_joint_discovery=0.0,
        )

        self.assertGreater(stats["discovery_rejection_feature_margin"], 0.0)

    def test_rejection_branch_distillation_is_active(self):
        class TinyRejectionModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(3, 3)
                self.classifier = torch.nn.Linear(3, 2)
                self.rejection_projector = torch.nn.Linear(3, 3)
                self.rejection_classifier = torch.nn.Linear(3, 2)
                self.rejection_uncertainty_head = torch.nn.Linear(3, 1)
                self.projector = torch.nn.Linear(3, 4)
                self.dropout_p = 0.0

            def forward(self, images, stochastic=False):
                features = self.encoder(images.mean(dim=(2, 3)))
                rejection_features = self.rejection_projector(features)
                return {
                    "logits": self.classifier(features),
                    "features": features,
                    "rejection_features": rejection_features,
                    "rejection_logits": self.rejection_classifier(rejection_features),
                    "proj": torch.nn.functional.normalize(self.projector(features), dim=-1),
                    "uncertainty": torch.sigmoid(
                        self.rejection_uncertainty_head(rejection_features)
                    ).squeeze(-1),
                }

            def rejection_forward(self, features):
                rejection_features = self.rejection_projector(features)
                return (
                    rejection_features,
                    self.rejection_classifier(rejection_features),
                    torch.sigmoid(
                        self.rejection_uncertainty_head(rejection_features)
                    ).squeeze(-1),
                )

        torch.manual_seed(31)
        student = TinyRejectionModel()
        teacher = TinyRejectionModel()
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        images = torch.rand(4, 3, 8, 8)
        labels = torch.tensor([0, 1, 0, 1])
        loader = [(images, labels, labels, torch.ones(4, dtype=torch.bool), torch.arange(4))]
        stats = train_one_epoch_student(
            student,
            teacher,
            loader,
            optimizer,
            torch.device("cpu"),
            alpha_rejection_kd=0.5,
            alpha_rejection_feat_kd=0.5,
            alpha_kd=0.0,
            alpha_feat_kd=0.0,
            alpha_supcon=0.0,
        )
        self.assertGreater(stats["rejection_kd"], 0.0)
        self.assertGreater(stats["rejection_feat_kd"], 0.0)
        self.assertEqual(stats["discovery_rejection_feature_separation"], 0.0)

    def test_mixed_pool_pu_objective_consumes_unlabeled_batches(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.classifier = torch.nn.Linear(3, 2)
                self.uncertainty_head = torch.nn.Linear(3, 1)
                self.projector = torch.nn.Linear(3, 4)
                self.dropout_p = 0.0

            def forward(self, images, stochastic=False):
                features = images.mean(dim=(2, 3))
                return {
                    "logits": self.classifier(features),
                    "features": features,
                    "proj": torch.nn.functional.normalize(self.projector(features), dim=-1),
                    "uncertainty": torch.sigmoid(self.uncertainty_head(features)).squeeze(-1),
                }

        torch.manual_seed(23)
        student = TinyModel()
        teacher = TinyModel()
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        known_images = torch.rand(2, 3, 8, 8)
        labels = torch.tensor([0, 1])
        known_loader = [
            (known_images, labels, labels, torch.ones(2, dtype=torch.bool), torch.arange(2))
        ]
        mixed_unlabeled_loader = [
            (torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8))
        ]
        stats = train_one_epoch_student(
            student,
            teacher,
            known_loader,
            optimizer,
            torch.device("cpu"),
            discovery_loader=mixed_unlabeled_loader,
            alpha_discovery_uncertainty_pu=0.1,
            discovery_uncertainty_known_prior=0.2,
            alpha_discovery=0.0,
            alpha_discovery_unknown=0.0,
            alpha_discovery_energy=0.0,
            alpha_discovery_uniform=0.0,
            alpha_discovery_feature_margin=0.0,
            alpha_discovery_feature_separation=0.0,
            alpha_discovery_boundary=0.0,
            alpha_discovery_knn_boundary=0.0,
            alpha_discovery_uncertainty_separation=0.0,
            alpha_discovery_selective_unknown=0.0,
            alpha_discovery_selective_energy=0.0,
            alpha_reciprocal=0.0,
            alpha_joint_discovery=0.0,
        )
        self.assertGreater(stats["discovery_uncertainty_pu"], 0.0)
        self.assertIn("discovery_uncertainty_feature_margin_weight_mean", stats)
        self.assertEqual(stats["discovery_uncertainty_feature_margin_weight_mean"], 0.0)

    def test_candidate_gated_knn_boundary_consumes_mixed_unlabeled_batches(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.classifier = torch.nn.Linear(3, 2)
                self.uncertainty_head = torch.nn.Linear(3, 1)
                self.projector = torch.nn.Linear(3, 4)
                self.dropout_p = 0.0

            def forward(self, images, stochastic=False):
                features = images.mean(dim=(2, 3))
                return {
                    "logits": self.classifier(features),
                    "features": features,
                    "proj": torch.nn.functional.normalize(self.projector(features), dim=-1),
                    "uncertainty": torch.sigmoid(self.uncertainty_head(features)).squeeze(-1),
                }

        torch.manual_seed(37)
        student = TinyModel()
        teacher = TinyModel()
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        known_images = torch.rand(4, 3, 8, 8)
        labels = torch.tensor([0, 1, 0, 1])
        known_loader = [
            (known_images, labels, labels, torch.ones(4, dtype=torch.bool), torch.arange(4))
        ]
        mixed_loader = [
            (torch.rand(4, 3, 8, 8), torch.rand(4, 3, 8, 8))
        ]
        support = {
            "features_by_class": [torch.tensor([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]]),
                                  torch.tensor([[0.0, 1.0, 0.0], [0.1, 0.9, 0.0]])],
            "radii": torch.tensor([0.5, 0.5]),
        }
        stats = train_one_epoch_student(
            student,
            teacher,
            known_loader,
            optimizer,
            torch.device("cpu"),
            discovery_loader=mixed_loader,
            discovery_pool_mode="mixed",
            discovery_feature_candidate_gating=True,
            discovery_select_ratio=0.5,
            discovery_select_mode="consensus",
            alpha_discovery_knn_boundary=0.1,
            discovery_knn_support=support,
            alpha_discovery=0.0,
            alpha_discovery_unknown=0.0,
            alpha_discovery_energy=0.0,
            alpha_discovery_uniform=0.0,
            alpha_discovery_feature_margin=0.0,
            alpha_discovery_feature_separation=0.0,
            alpha_discovery_boundary=0.0,
            alpha_discovery_uncertainty_separation=0.0,
            alpha_discovery_uncertainty_pu=0.0,
            alpha_discovery_selective_unknown=0.0,
            alpha_discovery_selective_energy=0.0,
            alpha_discovery_objectosphere=0.1,
            objectosphere_known_radius=2.0,
            alpha_reciprocal=0.0,
            alpha_joint_discovery=0.0,
        )
        self.assertGreater(stats["discovery_knn_boundary"], 0.0)
        self.assertGreater(stats["discovery_objectosphere"], 0.0)

    def test_soft_weighted_knn_boundary_records_feature_candidate_diagnostics(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.classifier = torch.nn.Linear(3, 2)
                self.uncertainty_head = torch.nn.Linear(3, 1)
                self.projector = torch.nn.Linear(3, 4)
                self.dropout_p = 0.0

            def forward(self, images, stochastic=False):
                features = images.mean(dim=(2, 3))
                return {
                    "logits": self.classifier(features),
                    "features": features,
                    "proj": torch.nn.functional.normalize(self.projector(features), dim=-1),
                    "uncertainty": torch.sigmoid(self.uncertainty_head(features)).squeeze(-1),
                }

        torch.manual_seed(38)
        student = TinyModel()
        teacher = TinyModel()
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        known_images = torch.rand(4, 3, 8, 8)
        labels = torch.tensor([0, 1, 0, 1])
        known_loader = [(known_images, labels, labels, torch.ones(4, dtype=torch.bool), torch.arange(4))]
        mixed_loader = [(torch.rand(4, 3, 8, 8), torch.rand(4, 3, 8, 8))]
        support = {
            "features_by_class": [
                torch.tensor([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]]),
                torch.tensor([[0.0, 1.0, 0.0], [0.1, 0.9, 0.0]]),
            ],
            "radii": torch.tensor([0.5, 0.5]),
        }
        stats = train_one_epoch_student(
            student,
            teacher,
            known_loader,
            optimizer,
            torch.device("cpu"),
            discovery_loader=mixed_loader,
            discovery_pool_mode="mixed",
            discovery_feature_candidate_gating=True,
            discovery_select_ratio=0.5,
            discovery_select_mode="entropy",
            discovery_knn_soft_weighting=True,
            alpha_discovery_knn_boundary=0.1,
            discovery_knn_support=support,
            alpha_discovery=0.0,
            alpha_discovery_unknown=0.0,
            alpha_discovery_energy=0.0,
            alpha_discovery_uniform=0.0,
            alpha_discovery_feature_margin=0.0,
            alpha_discovery_feature_separation=0.0,
            alpha_discovery_boundary=0.0,
            alpha_discovery_uncertainty_separation=0.0,
            alpha_discovery_uncertainty_pu=0.0,
            alpha_discovery_selective_unknown=0.0,
            alpha_discovery_selective_energy=0.0,
            alpha_reciprocal=0.0,
            alpha_joint_discovery=0.0,
        )
        self.assertGreater(stats["discovery_knn_boundary"], 0.0)
        self.assertGreater(stats["feature_candidate_ratio"], 0.0)
        self.assertGreater(stats["feature_candidate_weight_mean"], 0.0)

    def test_unknown_feature_separation_is_not_scaled_by_known_batch_size(self):
        unknown = torch.tensor([[1.0, 0.0]])
        one_known = torch.tensor([[0.5, 0.8660254]])
        repeated_known = one_known.repeat(64, 1)
        one = unknown_feature_separation_loss(
            one_known, unknown, similarity_margin=0.0, temperature=0.1
        )
        repeated = unknown_feature_separation_loss(
            repeated_known, unknown, similarity_margin=0.0, temperature=0.1
        )
        self.assertAlmostEqual(one.item(), repeated.item(), places=5)

    def test_outlier_exposure_uniform_loss_prefers_uniform_logits(self):
        uniform = torch.zeros(2, 3, requires_grad=True)
        concentrated = torch.tensor([[5.0, 0.0, 0.0]], requires_grad=True)
        uniform_loss = outlier_exposure_uniform_loss(uniform)
        concentrated_loss = outlier_exposure_uniform_loss(concentrated)
        self.assertLess(uniform_loss.item(), concentrated_loss.item())
        concentrated_loss.backward()
        self.assertTrue(torch.isfinite(concentrated.grad).all())

    def test_supervised_contrastive_loss_ignores_anchors_without_positives(self):
        features = torch.eye(4)
        labels = torch.tensor([0, 1, 2, 3])

        loss = supervised_contrastive_loss(features, labels)

        self.assertEqual(loss.item(), 0.0)

    def test_supervised_contrastive_loss_uses_positive_pairs(self):
        features = torch.tensor(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
                [0.1, 0.9],
            ]
        )
        labels = torch.tensor([0, 0, 1, 1])

        loss = supervised_contrastive_loss(features, labels)

        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)

    def test_superclass_aware_supcon_weight_one_matches_standard_supcon(self):
        features = torch.randn(8, 5, generator=torch.Generator().manual_seed(3))
        fine = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        coarse = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        expected = supervised_contrastive_loss(features, fine)
        actual = superclass_aware_supervised_contrastive_loss(
            features, fine, coarse, same_superclass_negative_weight=1.0
        )
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_superclass_aware_supcon_has_finite_feature_gradients(self):
        features = torch.randn(8, 5, requires_grad=True)
        fine = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        coarse = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        loss = superclass_aware_supervised_contrastive_loss(features, fine, coarse)
        loss.backward()
        self.assertGreater(float(loss), 0.0)
        self.assertIsNotNone(features.grad)
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertGreater(float(features.grad.norm()), 0.0)

    def test_superclass_aware_supcon_excludes_unlabelled_rows_and_validates(self):
        features = torch.randn(5, 4, generator=torch.Generator().manual_seed(9))
        fine = torch.tensor([0, 0, 1, 1, -1])
        coarse = torch.tensor([0, 0, 0, 0, -1])
        baseline = superclass_aware_supervised_contrastive_loss(
            features, fine, coarse
        )
        changed = features.clone()
        changed[-1] = torch.tensor([1000.0, -400.0, 200.0, 80.0])
        excluded = superclass_aware_supervised_contrastive_loss(
            changed, fine, coarse
        )
        self.assertTrue(torch.allclose(baseline, excluded, atol=1e-6))
        with self.assertRaisesRegex(ValueError, "same batch size"):
            superclass_aware_supervised_contrastive_loss(
                features, fine, coarse[:-1]
            )
        with self.assertRaisesRegex(ValueError, "positive"):
            superclass_aware_supervised_contrastive_loss(
                features, fine, coarse, same_superclass_negative_weight=0.0
            )

    def test_supervised_center_loss_compacts_same_class_features(self):
        close = torch.tensor(
            [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]],
            requires_grad=True,
        )
        spread = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]],
            requires_grad=True,
        )
        labels = torch.tensor([0, 0, 1, 1])
        close_loss = supervised_center_loss(close, labels)
        spread_loss = supervised_center_loss(spread, labels)
        close_loss.backward()
        self.assertLess(close_loss.item(), spread_loss.item())
        self.assertTrue(torch.isfinite(close.grad).all())

    def test_supervised_radius_loss_only_penalizes_outliers(self):
        features = torch.tensor(
            [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]],
            requires_grad=True,
        )
        labels = torch.tensor([0, 0, 1, 1])
        loss = supervised_radius_loss(features, labels, radius=0.01)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertEqual(
            supervised_radius_loss(features.detach(), labels, radius=1.0).item(),
            0.0,
        )

    def test_supervised_center_margin_loss_is_finite_and_differentiable(self):
        features = torch.tensor(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]],
            requires_grad=True,
        )
        labels = torch.tensor([0, 0, 1, 1])
        loss = supervised_center_margin_loss(features, labels, margin=0.2)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_proxy_contrastive_loss_works_without_batch_positive_pairs(self):
        features = torch.eye(3, requires_grad=True)
        labels = torch.tensor([0, 1, 2])
        proxies = torch.eye(3, requires_grad=True)

        loss = proxy_contrastive_loss(features, labels, proxies, temperature=0.1)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)
        self.assertIsNotNone(features.grad)

    def test_update_ema_model_smooths_parameters(self):
        source = torch.nn.Linear(1, 1, bias=False)
        ema = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            source.weight.fill_(2.0)
            ema.weight.fill_(0.0)

        update_ema_model(ema, source, decay=0.9)

        self.assertAlmostEqual(ema.weight.item(), 0.2, places=6)
        self.assertFalse(ema.training)


class ScoreBehaviorTest(unittest.TestCase):
    def test_hierarchical_entropy_uses_predicted_coarse_class(self):
        # Columns 0/1 belong to coarse class 10; columns 2/3 belong to 20.
        # The first sample is confident in coarse 10 but ambiguous within it.
        logits = np.array(
            [[4.0, 3.9, 0.0, 0.0], [0.0, 0.0, 5.0, 1.0]], dtype=np.float32
        )
        entropy, coarse = compute_hierarchical_entropy(logits, [10, 10, 20, 20])

        self.assertEqual(coarse.tolist(), [10, 20])
        self.assertGreater(entropy[0], entropy[1])
        self.assertTrue(np.all(entropy >= 0.0))

    def test_hierarchical_entropy_validates_mapping_shape(self):
        with self.assertRaises(ValueError):
            compute_hierarchical_entropy(np.zeros((2, 3)), [1, 2])

    def test_normalized_hierarchical_entropy_uses_known_validation_stats(self):
        outputs = {
            "logits": np.array(
                [[4.0, 3.9, 0.0, 0.0], [0.0, 0.0, 5.0, 1.0]],
                dtype=np.float32,
            ),
            "entropy": np.zeros(2),
            "epistemic": np.zeros(2),
            "aleatoric": np.zeros(2),
        }
        mapping = [10, 10, 20, 20]

        with self.assertRaises(ValueError):
            compute_open_score(
                outputs,
                score_mode="normalized_hierarchical_entropy",
                known_class_coarse_ids=mapping,
            )

        stats = fit_score_normalization(
            outputs,
            prototypes=None,
            gaussian_stats=None,
            known_class_coarse_ids=mapping,
        )
        score, _ = compute_open_score(
            outputs,
            score_mode="normalized_hierarchical_entropy",
            normalization=stats,
            known_class_coarse_ids=mapping,
        )
        self.assertIn("hierarchical_entropy", stats)
        self.assertTrue(np.isfinite(score).all())

    def test_relative_mahalanobis_uses_class_minus_background_density(self):
        stats = {
            "means": np.array([[0.0, 0.0], [4.0, 0.0]], dtype=np.float32),
            "variances": np.ones((2, 2), dtype=np.float32),
            "precision": np.eye(2, dtype=np.float32),
            "global_mean": np.array([2.0, 0.0], dtype=np.float32),
            "global_precision": np.eye(2, dtype=np.float32),
        }
        scores = compute_relative_mahalanobis_distance(
            np.array([[0.1, 0.0], [2.0, 0.0]], dtype=np.float32), stats
        )
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertGreater(scores[1], scores[0])

    def test_score_normalization_does_not_require_prototypes_for_entropy_stats(self):
        outputs = {
            "entropy": np.array([0.1, 0.2, 0.3]),
            "features": np.array([[0.0], [1.0], [2.0]], dtype=np.float32),
        }

        stats = fit_score_normalization(outputs, prototypes=None, gaussian_stats=None)

        self.assertIn("entropy", stats)
        self.assertNotIn("proto_dist", stats)

    def test_normalized_full_requires_known_validation_stats_and_is_finite(self):
        outputs = {
            "entropy": np.array([0.1, 0.2, 0.4, 0.8]),
            "epistemic": np.array([0.01, 0.02, 0.04, 0.08]),
            "aleatoric": np.array([0.2, 0.3, 0.5, 0.9]),
            "features": np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32),
        }
        prototypes = np.array([[0.0], [2.0]], dtype=np.float32)

        with self.assertRaises(ValueError):
            compute_open_score(outputs, prototypes=prototypes, score_mode="normalized_full")

        stats = fit_score_normalization(outputs, prototypes=prototypes, gaussian_stats=None)
        score, proto_dist = compute_open_score(
            outputs,
            prototypes=prototypes,
            score_mode="normalized_full",
            normalization=stats,
        )

        self.assertIn("epistemic", stats)
        self.assertIn("aleatoric", stats)
        self.assertIn("proto_dist", stats)
        self.assertEqual(score.shape, (4,))
        self.assertTrue(np.isfinite(score).all())
        self.assertTrue(np.isfinite(proto_dist).all())

    def test_feature_rejector_fusion_uses_validation_normalization(self):
        outputs = {
            "entropy": np.array([0.1, 0.2, 0.4, 0.8]),
            "epistemic": np.zeros(4),
            "aleatoric": np.zeros(4),
            "head_uncertainty": np.zeros(4),
            "features": np.array(
                [[1.0, 0.0], [0.9, 0.1], [0.1, 0.9], [0.0, 1.0]],
                dtype=np.float32,
            ),
            "logits": np.array(
                [[3.0, 0.0], [3.0, 0.0], [0.0, 3.0], [0.0, 3.0]],
                dtype=np.float32,
            ),
            "probs": np.array(
                [[0.95, 0.05], [0.95, 0.05], [0.05, 0.95], [0.05, 0.95]],
                dtype=np.float32,
            ),
            "labels": np.array([0, 0, 1, 1]),
            "feature_rejector_score": np.array([0.1, 0.2, 1.0, 1.2]),
            "known_support_score": np.array([0.8, 0.9, 1.4, 1.6]),
        }
        prototypes = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        normalization = fit_score_normalization(
            outputs, prototypes=prototypes, gaussian_stats=None
        )
        score, _ = compute_open_score(
            outputs,
            prototypes=prototypes,
            score_mode="feature_rejector_fusion",
            normalization=normalization,
            fusion_base_score="normalized_entropy_proto",
            fusion_rejector_weight=0.75,
        )
        self.assertEqual(score.shape, (4,))
        self.assertTrue(np.isfinite(score).all())
        self.assertGreater(score[-1], score[0])

        missing_support = dict(outputs)
        missing_support.pop("known_support_score")
        with self.assertRaises(ValueError):
            compute_open_score(
                missing_support,
                prototypes=prototypes,
                score_mode="feature_rejector_fusion",
                normalization=normalization,
                fusion_base_score="normalized_entropy_proto",
                fusion_rejector_weight=0.75,
            )

    def test_feature_rejector_uncertainty_fusion_requires_calibrated_validation_signal(self):
        outputs = {
            "entropy": np.array([0.1, 0.2, 0.4, 0.8]),
            "epistemic": np.zeros(4),
            "aleatoric": np.zeros(4),
            "head_uncertainty": np.array([0.1, 0.2, 0.7, 0.9]),
            "features": np.eye(4, dtype=np.float32),
            "logits": np.array(
                [[3.0, 0.0], [3.0, 0.0], [0.0, 3.0], [0.0, 3.0]],
                dtype=np.float32,
            ),
            "probs": np.array(
                [[0.95, 0.05], [0.95, 0.05], [0.05, 0.95], [0.05, 0.95]],
                dtype=np.float32,
            ),
            "feature_rejector_score": np.array([0.1, 0.2, 1.0, 1.2]),
            "calibrated_uncertainty_error": np.array([0.0, 0.2, 0.7, 1.0]),
        }
        normalization = {
            "feature_rejector_score": {"mean": 0.625, "std": 0.5},
            "calibrated_uncertainty_error": {"mean": 0.475, "std": 0.45},
        }
        score, _ = compute_open_score(
            outputs,
            score_mode="feature_rejector_uncertainty_fusion",
            normalization=normalization,
        )
        self.assertEqual(score.shape, (4,))
        self.assertTrue(np.isfinite(score).all())
        self.assertGreater(score[-1], score[0])

        missing_calibration = dict(outputs)
        missing_calibration.pop("calibrated_uncertainty_error")
        with self.assertRaisesRegex(ValueError, "calibrated uncertainty"):
            compute_open_score(
                missing_calibration,
                score_mode="feature_rejector_uncertainty_fusion",
                normalization=normalization,
            )

    def test_feature_rejector_uncertainty_conjunction_uses_minimum_of_normalized_components(self):
        outputs = {
            "entropy": np.array([0.1, 0.2, 0.4, 0.8]),
            "epistemic": np.zeros(4),
            "aleatoric": np.zeros(4),
            "head_uncertainty": np.array([0.1, 0.2, 0.7, 0.9]),
            "features": np.eye(4, dtype=np.float32),
            "logits": np.array(
                [[3.0, 0.0], [3.0, 0.0], [0.0, 3.0], [0.0, 3.0]],
                dtype=np.float32,
            ),
            "probs": np.array(
                [[0.95, 0.05], [0.95, 0.05], [0.05, 0.95], [0.05, 0.95]],
                dtype=np.float32,
            ),
            "feature_rejector_score": np.array([0.1, 0.2, 1.0, 1.2]),
            "calibrated_uncertainty_error": np.array([0.0, 0.2, 0.7, 1.0]),
        }
        normalization = {
            "feature_rejector_score": {"mean": 0.625, "std": 0.5},
            "calibrated_uncertainty_error": {"mean": 0.475, "std": 0.45},
        }
        score, _ = compute_open_score(
            outputs,
            score_mode="feature_rejector_uncertainty_conjunction",
            normalization=normalization,
        )
        expected = np.minimum(
            (outputs["feature_rejector_score"] - 0.625) / 0.5,
            (outputs["calibrated_uncertainty_error"] - 0.475) / 0.45,
        )
        np.testing.assert_allclose(score, expected)
        self.assertTrue(np.isfinite(score).all())

        missing_calibration = dict(outputs)
        missing_calibration.pop("calibrated_uncertainty_error")
        with self.assertRaisesRegex(ValueError, "calibrated uncertainty"):
            compute_open_score(
                missing_calibration,
                score_mode="feature_rejector_uncertainty_conjunction",
                normalization=normalization,
            )

    def test_empirical_rank_normalization_is_monotonic_and_tie_stable(self):
        values = np.array([0.0, 1.0, 1.0, 3.0, 5.0])
        reference = np.array([1.0, 1.0, 3.0, 5.0])
        ranks = empirical_rank_normalize_numpy(values, reference)

        self.assertTrue(np.all(np.isfinite(ranks)))
        self.assertTrue(np.all(np.diff(ranks) >= 0.0))
        self.assertEqual(ranks[1], ranks[2])
        self.assertLess(ranks[0], ranks[1])
        self.assertEqual(ranks[-1], 1.0)

        with self.assertRaisesRegex(ValueError, "sorted values"):
            empirical_rank_normalize_numpy(values, {})

    def test_feature_rejector_uncertainty_rank_fusion_uses_validation_rank_references(self):
        outputs = {
            "entropy": np.zeros(3),
            "epistemic": np.zeros(3),
            "aleatoric": np.zeros(3),
            "head_uncertainty": np.array([0.1, 0.5, 0.9]),
            "feature_rejector_score": np.array([0.2, 0.6, 1.0]),
        }
        normalization = fit_score_normalization(outputs, prototypes=None, gaussian_stats=None)
        score, _ = compute_open_score(
            outputs,
            score_mode="feature_rejector_uncertainty_rank_fusion",
            normalization=normalization,
        )

        expected = 0.5 * (
            empirical_rank_normalize_numpy(
                outputs["feature_rejector_score"],
                normalization["feature_rejector_score_rank_reference"],
            )
            + empirical_rank_normalize_numpy(
                outputs["head_uncertainty"],
                normalization["head_uncertainty_rank_reference"],
            )
        )
        np.testing.assert_allclose(score, expected)
        self.assertEqual(score[0], 1.0 / 3.0)
        self.assertEqual(score[-1], 1.0)

        missing_reference = dict(normalization)
        missing_reference.pop("head_uncertainty_rank_reference")
        with self.assertRaisesRegex(ValueError, "rank references"):
            compute_open_score(
                outputs,
                score_mode="feature_rejector_uncertainty_rank_fusion",
                normalization=missing_reference,
            )

    def test_feature_rejector_uncertainty_rank_fusion_does_not_require_zscore_stats(self):
        outputs = {
            "entropy": np.zeros(2),
            "epistemic": np.zeros(2),
            "aleatoric": np.zeros(2),
            "head_uncertainty": np.array([0.1, 0.9]),
            "feature_rejector_score": np.array([0.2, 1.0]),
        }
        normalization = {
            "head_uncertainty_rank_reference": {"sorted": [0.1, 0.9]},
            "feature_rejector_score_rank_reference": {"sorted": [0.2, 1.0]},
        }
        score, _ = compute_open_score(
            outputs,
            score_mode="feature_rejector_uncertainty_rank_fusion",
            normalization=normalization,
        )
        self.assertTrue(np.all(np.isfinite(score)))

        validation_ranks = empirical_rank_normalize_numpy(
            outputs["feature_rejector_score"],
            normalization["feature_rejector_score_rank_reference"],
        )
        self.assertEqual(validation_ranks.tolist(), [0.5, 1.0])

    def test_knn_ood_uses_nearest_known_projection_distances(self):
        outputs = {"features": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)}
        attach_knn_distances(
            outputs,
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            k=1,
            feature_key="features",
        )
        np.testing.assert_allclose(outputs["knn_distance"], np.array([0.0, 0.0]), atol=1e-6)

        outputs["entropy"] = np.array([0.1, 0.5])
        outputs["epistemic"] = np.zeros(2)
        outputs["aleatoric"] = np.zeros(2)
        outputs["probs"] = np.array([[0.9, 0.1], [0.5, 0.5]])
        outputs["features"] = np.zeros((2, 2), dtype=np.float32)
        score, _ = compute_open_score(outputs, score_mode="knn_distance")
        np.testing.assert_allclose(score, outputs["knn_distance"])

    def test_knn_ood_can_use_independent_rejection_features(self):
        outputs = {
            "features": np.array([[0.0, 1.0]], dtype=np.float32),
            "rejection_features": np.array([[1.0, 0.0]], dtype=np.float32),
        }
        bank = {
            "features": np.array(
                [[1.0, 0.0], [0.0, 1.0]], dtype=np.float32
            ),
            "labels": np.array([0, 1], dtype=np.int64),
        }
        attach_knn_distances(
            outputs, bank, k=1, feature_key="rejection_features"
        )
        # The rejection branch is aligned with the first bank vector, while
        # the shared feature is intentionally aligned with the second one.
        self.assertAlmostEqual(float(outputs["knn_distance"][0]), 0.0, places=6)

    def test_knn_distance_can_be_conditioned_on_predicted_class(self):
        outputs = {
            "features": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            "logits": np.array([[3.0, 0.0], [0.0, 3.0]], dtype=np.float32),
        }
        bank = {
            "features": np.array(
                [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [0.6, 0.8]],
                dtype=np.float32,
            ),
            "labels": np.array([0, 0, 1, 1], dtype=np.int64),
        }
        attach_knn_distances(outputs, bank, k=1, feature_key="features")
        np.testing.assert_allclose(
            outputs["knn_predicted_class_distance"], np.array([0.0, 0.0]), atol=1e-6
        )

    def test_knn_class_radii_exclude_self_and_relative_distance_is_scale_adjusted(self):
        bank = {
            "features": np.array(
                [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [0.6, 0.8]],
                dtype=np.float32,
            ),
            "labels": np.array([0, 0, 1, 1], dtype=np.int64),
        }
        bank["class_support_radii"] = estimate_classwise_knn_radii(
            bank["features"], bank["labels"], k=1, quantile=0.95
        )
        outputs = {
            "features": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            "logits": np.array([[3.0, 0.0], [0.0, 3.0]], dtype=np.float32),
        }
        attach_knn_distances(outputs, bank, k=1, feature_key="features")
        self.assertEqual(len(bank["class_support_radii"]), 2)
        self.assertTrue(np.isfinite(outputs["knn_predicted_class_relative_distance"]).all())
        self.assertTrue(np.isfinite(outputs["knn_predicted_class_support"]).all())
        self.assertTrue(((outputs["knn_predicted_class_support"] >= 0.0) &
                         (outputs["knn_predicted_class_support"] <= 1.0)).all())
        self.assertTrue(np.isfinite(outputs["knn_min_class_distance"]).all())
        self.assertTrue(np.isfinite(outputs["knn_min_class_relative_distance"]).all())

    def test_min_class_knn_distance_checks_support_beyond_predicted_class(self):
        bank = {
            "features": np.array(
                [[1.0, 0.0], [0.99, 0.1], [0.0, 1.0], [0.1, 0.99]],
                dtype=np.float32,
            ),
            "labels": np.array([0, 0, 1, 1], dtype=np.int64),
        }
        bank["class_support_radii"] = estimate_classwise_knn_radii(
            bank["features"], bank["labels"], k=1, quantile=0.95
        )
        outputs = {
            # The classifier predicts class 0, but the feature is close to class 1.
            "features": np.array([[0.0, 1.0]], dtype=np.float32),
            "logits": np.array([[4.0, 0.0]], dtype=np.float32),
        }
        attach_knn_distances(outputs, bank, k=1, feature_key="features")
        self.assertGreater(outputs["knn_predicted_class_distance"][0], 0.5)
        self.assertLess(outputs["knn_min_class_distance"][0], 1e-5)
        self.assertLess(
            outputs["knn_min_class_relative_distance"][0],
            outputs["knn_predicted_class_relative_distance"][0],
        )

    def test_min_class_relative_knn_score_uses_known_validation_statistics(self):
        outputs = {
            "features": np.zeros((3, 2), dtype=np.float32),
            "entropy": np.array([0.1, 0.2, 0.3]),
            "epistemic": np.zeros(3),
            "aleatoric": np.zeros(3),
            "knn_min_class_relative_distance": np.array([1.0, 2.0, 3.0]),
        }
        stats = fit_score_normalization(outputs, prototypes=None, gaussian_stats=None)
        score, _ = compute_open_score(
            outputs,
            score_mode="normalized_entropy_min_class_relative_knn",
            normalization=stats,
        )
        self.assertTrue(np.isfinite(score).all())

    def test_min_class_raw_knn_score_uses_known_validation_statistics(self):
        outputs = {
            "features": np.zeros((3, 2), dtype=np.float32),
            "entropy": np.array([0.1, 0.2, 0.3]),
            "epistemic": np.zeros(3),
            "aleatoric": np.zeros(3),
            "knn_min_class_distance": np.array([1.0, 2.0, 3.0]),
        }
        stats = fit_score_normalization(outputs, prototypes=None, gaussian_stats=None)
        score, _ = compute_open_score(
            outputs,
            score_mode="normalized_entropy_min_class_knn",
            normalization=stats,
        )
        self.assertTrue(np.isfinite(score).all())

    def test_uncertainty_corrected_min_class_knn_score_is_finite(self):
        outputs = {
            "features": np.zeros((3, 2), dtype=np.float32),
            "entropy": np.array([0.1, 0.2, 0.3]),
            "head_uncertainty": np.array([0.2, 0.4, 0.6]),
            "epistemic": np.zeros(3),
            "aleatoric": np.zeros(3),
            "knn_min_class_distance": np.array([1.0, 2.0, 3.0]),
        }
        stats = fit_score_normalization(outputs, prototypes=None, gaussian_stats=None)
        score, _ = compute_open_score(
            outputs,
            score_mode="normalized_entropy_uncertainty_min_class_knn",
            normalization=stats,
        )
        self.assertTrue(np.isfinite(score).all())

    def test_uncertainty_score_weight_is_zero_identity_and_linear(self):
        outputs = {
            "features": np.zeros((4, 2), dtype=np.float32),
            "entropy": np.array([0.1, 0.3, 0.6, 0.9], dtype=np.float32),
            "head_uncertainty": np.array([0.8, 0.2, 0.5, 0.1], dtype=np.float32),
            "epistemic": np.zeros(4),
            "aleatoric": np.zeros(4),
            "knn_min_class_distance": np.array([1.0, 1.5, 2.0, 4.0]),
        }
        stats = fit_score_normalization(outputs, prototypes=None, gaussian_stats=None)
        base, _ = compute_open_score(
            outputs,
            score_mode="normalized_entropy_min_class_knn",
            normalization=stats,
        )
        zero, _ = compute_open_score(
            outputs,
            score_mode="normalized_entropy_uncertainty_min_class_knn",
            normalization=stats,
            uncertainty_score_weight=0.0,
        )
        quarter, _ = compute_open_score(
            outputs,
            score_mode="normalized_entropy_uncertainty_min_class_knn",
            normalization=stats,
            uncertainty_score_weight=0.25,
        )
        three_quarters, _ = compute_open_score(
            outputs,
            score_mode="normalized_entropy_uncertainty_min_class_knn",
            normalization=stats,
            uncertainty_score_weight=0.75,
        )
        uncertainty_z = (
            outputs["head_uncertainty"] - stats["head_uncertainty"]["mean"]
        ) / stats["head_uncertainty"]["std"]
        np.testing.assert_allclose(zero, base, atol=1e-6)
        np.testing.assert_allclose(quarter - base, 0.25 * uncertainty_z, atol=1e-6)
        np.testing.assert_allclose(
            three_quarters - base, 0.75 * uncertainty_z, atol=1e-6
        )

    def test_uncertainty_pu_risk_weights_are_label_free_bounded_and_ranked(self):
        logits = torch.tensor(
            [[4.0, 0.0], [1.0, 1.0], [0.0, 4.0]], dtype=torch.float32
        )
        uncertainty = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32)
        features = torch.tensor(
            [[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]], dtype=torch.float32
        )
        prototypes = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32
        )
        weights = compute_uncertainty_pu_unlabeled_weights(
            logits,
            uncertainty=uncertainty,
            features=features,
            prototypes=prototypes,
            mode="distance_consensus",
            temperature=0.5,
        )
        self.assertEqual(tuple(weights.shape), (3,))
        self.assertTrue(torch.isfinite(weights).all())
        self.assertGreaterEqual(weights.min().item(), 0.0)
        self.assertLessEqual(weights.max().item(), 1.0)
        self.assertLess(weights[0].item(), weights[-1].item())

        neighbor_weights = compute_uncertainty_pu_unlabeled_weights(
            logits,
            uncertainty=uncertainty,
            features=features,
            prototypes=prototypes,
            mode="distance_neighbor_consensus",
            temperature=0.5,
            neighbor_k=2,
        )
        self.assertEqual(tuple(neighbor_weights.shape), (3,))
        self.assertTrue(torch.isfinite(neighbor_weights).all())
        self.assertTrue(torch.all(neighbor_weights >= 0.0))

    def test_classwise_predicted_knn_normalization_uses_known_validation_classes(self):
        outputs = {
            "features": np.zeros((4, 2), dtype=np.float32),
            "logits": np.array(
                [[3, 0], [3, 0], [0, 3], [0, 3]], dtype=np.float32
            ),
            "labels": np.array([0, 0, 1, 1]),
            "entropy": np.array([0.0, 1.0, 0.0, 1.0]),
            "epistemic": np.zeros(4),
            "aleatoric": np.zeros(4),
            "knn_predicted_class_distance": np.array([1.0, 3.0, 10.0, 14.0]),
        }
        stats = fit_score_normalization(outputs, prototypes=None, gaussian_stats=None)
        classwise = stats["knn_predicted_class_distance_classwise"]
        self.assertEqual(classwise["count"], [2, 2])
        score, _ = compute_open_score(
            outputs,
            score_mode="normalized_entropy_predicted_class_knn",
            normalization=stats,
        )
        self.assertTrue(np.isfinite(score).all())

    def test_three_signal_score_adds_known_validation_standardized_components(self):
        outputs = {
            "features": np.array([[0.0, 0.0], [2.0, 0.0]], dtype=np.float32),
            "entropy": np.array([1.0, 3.0], dtype=np.float32),
            "epistemic": np.zeros(2, dtype=np.float32),
            "aleatoric": np.zeros(2, dtype=np.float32),
            "knn_distance": np.array([2.0, 6.0], dtype=np.float32),
        }
        gaussian_stats = {
            "means": np.array([[0.0, 0.0]], dtype=np.float32),
            "variances": np.ones((1, 2), dtype=np.float32),
        }
        normalization = {
            "entropy": {"mean": 1.0, "std": 1.0},
            "mahalanobis": {"mean": 1.0, "std": 1.0},
            "knn_distance": {"mean": 2.0, "std": 2.0},
        }
        score, _ = compute_open_score(
            outputs,
            score_mode="normalized_entropy_mahalanobis_knn",
            normalization=normalization,
            gaussian_stats=gaussian_stats,
        )
        # Entropy z-scores [0, 2], Mahalanobis z-scores [-1, 1],
        # and kNN-distance z-scores [0, 2].
        np.testing.assert_allclose(score, np.array([-1.0, 5.0]), atol=1e-6)

    def test_gaussian_nll_prefers_features_near_known_class_distribution(self):
        stats = {
            "means": np.array([[0.0, 0.0], [3.0, 3.0]], dtype=np.float32),
            "variances": np.ones((2, 2), dtype=np.float32),
        }
        nll = compute_gaussian_nll(
            np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32), stats
        )
        self.assertLess(nll[0], nll[1])

    def test_logit_scores_have_expected_unknown_direction(self):
        outputs = {
            "logits": np.array([[5.0, 1.0, 0.0], [1.0, 1.1, 1.0]], dtype=np.float32),
            "entropy": np.zeros(2),
            "epistemic": np.zeros(2),
            "aleatoric": np.zeros(2),
        }
        max_logit, _ = compute_open_score(outputs, score_mode="max_logit")
        margin, _ = compute_open_score(outputs, score_mode="logit_margin")
        self.assertLess(max_logit[0], max_logit[1])
        self.assertLess(margin[0], margin[1])

    def test_uncertainty_scores_are_available_for_open_detection(self):
        outputs = {
            "logits": np.array([[5.0, 1.0], [1.0, 1.1]], dtype=np.float32),
            "entropy": np.array([0.1, 0.6]),
            "epistemic": np.zeros(2),
            "aleatoric": np.zeros(2),
            "head_uncertainty": np.array([0.1, 0.8]),
        }
        score, _ = compute_open_score(outputs, score_mode="head_uncertainty")
        np.testing.assert_allclose(score, outputs["head_uncertainty"])
        combined, _ = compute_open_score(outputs, score_mode="margin_uncertainty")
        self.assertGreater(combined[1], combined[0])

    def test_vim_residual_is_zero_inside_known_subspace(self):
        outputs = {"features": np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)}
        stats = {
            "center": np.zeros(2, dtype=np.float32),
            "components": np.array([[1.0, 0.0]], dtype=np.float32),
        }
        attach_vim_residual(outputs, stats)
        self.assertAlmostEqual(outputs["vim_residual"][0], 0.0, places=6)
        self.assertAlmostEqual(outputs["vim_residual"][1], 2.0, places=6)

    def test_classwise_novel_mass_score_uses_known_class_statistics(self):
        outputs = {
            "entropy": np.zeros(4),
            "epistemic": np.zeros(4),
            "aleatoric": np.zeros(4),
            "features": np.arange(4, dtype=np.float32).reshape(4, 1),
            "logits": np.array(
                [[4.0, 0.0], [3.0, 0.0], [0.0, 3.0], [0.0, 4.0]],
                dtype=np.float32,
            ),
            "unified_novel_mass": np.array([0.1, 0.3, 0.2, 0.4]),
        }
        stats = fit_score_normalization(outputs, prototypes=None, gaussian_stats=None)
        score, _ = compute_open_score(
            outputs,
            score_mode="classwise_unified_novel_mass",
            normalization=stats,
        )

        self.assertIn("unified_novel_mass_classwise", stats)
        self.assertTrue(np.isfinite(score).all())
        self.assertGreater(score[1], score[0])

    def test_uncertainty_aware_novel_mass_score_uses_known_statistics(self):
        outputs = {
            "entropy": np.array([0.1, 0.4, 0.8]),
            "epistemic": np.zeros(3),
            "aleatoric": np.zeros(3),
            "features": np.arange(3, dtype=np.float32).reshape(3, 1),
            "logits": np.array([[4.0, 0.0], [2.0, 1.0], [1.0, 1.0]], dtype=np.float32),
            "unified_novel_mass": np.array([0.1, 0.2, 0.3]),
        }
        stats = fit_score_normalization(outputs, prototypes=None, gaussian_stats=None)
        score, _ = compute_open_score(
            outputs,
            score_mode="normalized_unified_novel_mass_entropy",
            normalization=stats,
        )
        self.assertIn("unified_novel_mass", stats)
        self.assertTrue(np.isfinite(score).all())
        self.assertGreater(score[2], score[0])

    def test_odin_score_requires_extracted_odin_values(self):
        outputs = {
            "entropy": np.array([0.1, 0.2]),
            "epistemic": np.array([0.0, 0.0]),
            "aleatoric": np.array([0.0, 0.0]),
            "probs": np.array([[0.9, 0.1], [0.6, 0.4]]),
            "features": np.array([[0.0], [1.0]], dtype=np.float32),
        }

        with self.assertRaises(ValueError):
            compute_open_score(outputs, score_mode="odin_msp")

        outputs["odin_msp"] = np.array([0.05, 0.4])
        score, _ = compute_open_score(outputs, score_mode="odin_msp")

        np.testing.assert_allclose(score, np.array([0.05, 0.4]))

    def test_shared_mahalanobis_uses_precision_matrix(self):
        features = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        stats = {
            "means": np.array([[0.0, 0.0]], dtype=np.float32),
            "variances": np.array([[1.0, 4.0]], dtype=np.float32),
            "precision": np.array([[2.0, 0.0], [0.0, 0.5]], dtype=np.float32),
        }

        diag = compute_mahalanobis_distance(features, stats, covariance="diag")
        shared = compute_mahalanobis_distance(features, stats, covariance="shared")

        np.testing.assert_allclose(diag, np.array([0.5, 0.5]))
        np.testing.assert_allclose(shared, np.array([1.0, 1.0]))

    def test_chunked_mahalanobis_matches_full_batch_for_both_covariances(self):
        rng = np.random.default_rng(17)
        features = rng.normal(size=(23, 7)).astype(np.float32)
        means = rng.normal(size=(5, 7)).astype(np.float32)
        variances = np.exp(rng.normal(size=(5, 7))).astype(np.float32)
        matrix = rng.normal(size=(7, 7))
        precision = (matrix.T @ matrix + np.eye(7)).astype(np.float32)
        stats = {"means": means, "variances": variances, "precision": precision}

        for covariance in ("diag", "shared"):
            full_batch = compute_mahalanobis_distance(
                features, stats, covariance=covariance, chunk_size=len(features)
            )
            chunked = compute_mahalanobis_distance(
                features, stats, covariance=covariance, chunk_size=4
            )
            np.testing.assert_allclose(chunked, full_batch, rtol=1e-6, atol=1e-6)

    def test_non_mahalanobis_score_skips_mahalanobis_computation(self):
        outputs = {
            "entropy": np.array([0.1, 0.2]),
            "epistemic": np.zeros(2),
            "aleatoric": np.zeros(2),
            "probs": np.array([[0.9, 0.1], [0.6, 0.4]]),
            "features": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
        }
        # Deliberately incompatible precision shape: non-Mahalanobis scores
        # should not touch this statistic.
        stats = {
            "means": np.zeros((1, 2), dtype=np.float32),
            "variances": np.ones((1, 2), dtype=np.float32),
            "precision": np.zeros((3, 3), dtype=np.float32),
        }

        score, _ = compute_open_score(
            outputs,
            score_mode="entropy_only",
            gaussian_stats=stats,
        )

        np.testing.assert_allclose(score, outputs["entropy"])

    def test_select_discovery_candidates_picks_high_entropy_samples(self):
        logits = torch.tensor(
            [
                [5.0, 0.0],
                [0.0, 0.0],
                [4.0, 0.0],
                [0.1, 0.1],
            ]
        )

        mask = select_discovery_candidates(logits, ratio=0.5, mode="entropy")

        self.assertEqual(mask.sum().item(), 2)
        self.assertTrue(mask[1].item())
        self.assertTrue(mask[3].item())

    def test_knn_vote_entropy_candidate_selection_is_fixed_budget_and_deterministic(self):
        support = np.asarray(
            [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]],
            dtype=np.float32,
        )
        labels = np.asarray([0, 0, 1, 1], dtype=np.int64)
        pool = np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]],
            dtype=np.float32,
        )
        first_mask, first_entropy = select_knn_vote_entropy_candidates(
            support, labels, pool, ratio=0.5, k=2
        )
        second_mask, second_entropy = select_knn_vote_entropy_candidates(
            support, labels, pool, ratio=0.5, k=2
        )
        self.assertEqual(int(first_mask.sum()), 2)
        np.testing.assert_array_equal(first_mask, second_mask)
        np.testing.assert_array_equal(first_entropy, second_entropy)
        self.assertTrue(first_mask[2])

    def test_knn_vote_entropy_candidates_validate_label_and_feature_shapes(self):
        support = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        pool = np.asarray([[1.0, 1.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "support_labels"):
            select_knn_vote_entropy_candidates(support, np.asarray([0]), pool)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            select_knn_vote_entropy_candidates(
                support, np.asarray([0, 1]), np.asarray([[1.0, 0.0, 1.0]])
            )
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            select_knn_vote_entropy_candidates(
                support, np.asarray([0.0, 1.0]), pool
            )

    def test_knn_classifier_disagreement_uses_only_known_votes_and_classifier_logits(self):
        support = np.asarray(
            [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]],
            dtype=np.float32,
        )
        labels = np.asarray([0, 0, 1, 1], dtype=np.int64)
        pool = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.99, 0.01], [0.01, 0.99]])
        logits = np.asarray([[4.0, 0.0], [0.0, 4.0], [0.0, 4.0], [4.0, 0.0]])
        mask, disagreement = select_knn_classifier_disagreement_candidates(
            support, labels, pool, logits, ratio=0.5, k=2
        )
        self.assertEqual(int(mask.sum()), 2)
        np.testing.assert_array_equal(disagreement, [0.0, 0.0, 1.0, 1.0])
        np.testing.assert_array_equal(mask, [False, False, True, True])

    def test_dual_representation_rank_fusion_has_fixed_budget_and_equal_weight(self):
        shared = np.asarray([0.0, 0.2, 0.8, 1.0])
        rejection = np.asarray([1.0, 0.8, 0.2, 0.0])
        mask, score = select_dual_representation_candidates(
            shared, rejection, ratio=0.5, fusion_weight=0.5
        )
        self.assertEqual(int(mask.sum()), 2)
        np.testing.assert_array_equal(score, np.full(4, 0.5))
        np.testing.assert_array_equal(mask, [True, True, False, False])

    def test_shared_support_veto_prioritizes_outside_points_then_rejection_risk(self):
        shared = np.asarray([-1.0, 0.1, 0.2, -0.2, 0.3])
        rejection = np.asarray([100.0, 0.1, 0.9, 50.0, 0.5])
        mask, report = select_shared_support_veto_candidates(
            shared, rejection, ratio=0.4
        )
        np.testing.assert_array_equal(mask, [False, False, True, False, True])
        self.assertEqual(report["shared_outside_support_pool_count"], 3)
        self.assertEqual(report["selected_outside_shared_support"], 2)
        self.assertEqual(int(mask.sum()), 2)

    def test_validation_classwise_percentiles_use_known_reference_and_fixed_budget(self):
        val_scores = np.asarray([0.0, 0.1, 0.2, 1.0, 1.1, 1.2])
        val_logits = np.asarray([[4, 0], [4, 0], [4, 0], [0, 4], [0, 4], [0, 4]])
        pool_scores = np.asarray([0.05, 0.15, 0.25, 1.05, 1.15, 1.25])
        pool_logits = val_logits.copy()
        mask, percentile, report = select_validation_classwise_percentile_candidates(
            val_scores, val_logits, pool_scores, pool_logits, ratio=1 / 3,
            min_class_samples=3,
        )
        self.assertEqual(int(mask.sum()), 2)
        np.testing.assert_array_equal(percentile, [1/3, 2/3, 1.0, 1/3, 2/3, 1.0])
        self.assertEqual(report["fallback_predicted_classes"], [])

    def test_validation_classwise_percentiles_exclude_unknown_reference_rows(self):
        val_scores = np.asarray([0.0, 0.1, 0.2, 100.0])
        val_logits = np.asarray([[4, 0], [4, 0], [4, 0], [0, 4]])
        pool_scores = np.asarray([0.05, 0.15, 0.25])
        pool_logits = np.asarray([[4, 0], [4, 0], [4, 0]])
        mask, percentile, report = select_validation_classwise_percentile_candidates(
            val_scores, val_logits, pool_scores, pool_logits,
            ratio=1 / 3, min_class_samples=3,
            validation_is_known=np.asarray([True, True, True, False]),
        )
        np.testing.assert_array_equal(percentile, [1 / 3, 2 / 3, 1.0])
        self.assertEqual(int(mask.sum()), 1)
        self.assertEqual(report["known_validation_count"], 3)
        self.assertEqual(report["excluded_unknown_validation_count"], 1)

    def test_validation_classwise_percentiles_reject_all_unknown_reference(self):
        with self.assertRaisesRegex(ValueError, "known validation"):
            select_validation_classwise_percentile_candidates(
                np.asarray([0.1]), np.asarray([[1.0, 0.0]]),
                np.asarray([0.2]), np.asarray([[1.0, 0.0]]),
                validation_is_known=np.asarray([False]),
            )

    def test_support_distance_candidates_use_all_class_supports(self):
        bank = {
            "features_by_class": [
                torch.tensor([[1.0, 0.0], [0.98, 0.02]]),
                torch.tensor([[-1.0, 0.0], [-0.98, 0.02]]),
            ],
            "radii": torch.tensor([0.05, 0.05]),
        }
        features = torch.tensor(
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
        )
        mask = select_support_distance_candidates(features, bank, ratio=0.5, k=1)
        self.assertEqual(mask.sum().item(), 2)
        self.assertTrue(mask[2].item())
        self.assertTrue(mask[3].item())

    def test_support_boundary_candidates_prioritize_near_support_boundary(self):
        bank = {
            "features_by_class": [
                torch.tensor([[1.0, 0.0]]),
                torch.tensor([[0.0, 1.0]]),
            ],
            "radii": torch.tensor([0.2, 0.2]),
        }
        features = torch.tensor(
            [
                [1.0, 0.0],       # deep inside class 0 support
                [0.8, 0.6],       # exactly at class 0 boundary
                [0.6, 0.8],       # exactly at class 1 boundary
                [-1.0, 0.0],      # far outside both supports
            ]
        )
        mask = select_support_boundary_candidates(features, bank, ratio=0.5, k=1)
        self.assertEqual(mask.sum().item(), 2)
        self.assertTrue(mask[1].item())
        self.assertTrue(mask[2].item())
        self.assertFalse(mask[3].item())

    def test_support_boundary_candidates_handle_empty_batch(self):
        bank = {
            "features_by_class": [torch.tensor([[1.0, 0.0]])],
            "radii": torch.tensor([0.2]),
        }
        mask = select_support_boundary_candidates(
            torch.empty(0, 2), bank, ratio=0.5, k=1
        )
        self.assertEqual(mask.shape, (0,))
        self.assertEqual(mask.dtype, torch.bool)

    def test_cross_view_candidate_aggregation_is_explicit_and_label_free(self):
        first = torch.tensor([True, True, False, False])
        second = torch.tensor([True, False, True, False])
        intersection = aggregate_cross_view_candidate_masks(first, second)
        union = aggregate_cross_view_candidate_masks(first, second, mode="union")
        budgeted = aggregate_cross_view_candidate_masks(
            first,
            second,
            mode="union_budgeted",
            first_score=torch.tensor([0.1, 0.9, 0.8, 0.0]),
            second_score=torch.tensor([0.2, 0.1, 0.7, 0.0]),
        )
        self.assertTrue(torch.equal(intersection, torch.tensor([True, False, False, False])))
        self.assertTrue(torch.equal(union, torch.tensor([True, True, True, False])))
        self.assertTrue(torch.equal(budgeted, torch.tensor([False, True, False, False])))
        with self.assertRaises(ValueError):
            aggregate_cross_view_candidate_masks(first, second, mode="invalid")

    def test_confident_boundary_candidates_combine_boundary_and_confidence(self):
        features = torch.tensor(
            [
                [1.0, 0.0],       # confident but deep inside class 0
                [0.8, 0.6],       # near class 0 boundary, confident
                [0.6, 0.8],       # near class 1 boundary, confident
                [-1.0, 0.0],      # far from predicted class support
            ]
        )
        logits = torch.tensor(
            [
                [8.0, 0.0],
                [7.0, 0.0],
                [0.0, 7.0],
                [7.0, 0.0],
            ]
        )
        mask = select_confident_boundary_candidates(
            features,
            logits,
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            torch.tensor([0.2, 0.2]),
            ratio=0.5,
            confidence_weight=0.5,
        )
        self.assertEqual(mask.sum().item(), 2)
        self.assertTrue(mask[1].item())
        self.assertTrue(mask[2].item())

    def test_confident_boundary_candidates_validate_shapes_and_weight(self):
        with self.assertRaises(ValueError):
            select_confident_boundary_candidates(
                torch.ones(2, 2),
                torch.ones(2, 2),
                torch.ones(3, 2),
                torch.ones(3),
            )
        with self.assertRaises(ValueError):
            select_confident_boundary_candidates(
                torch.ones(2, 2),
                torch.ones(2, 2),
                torch.ones(2, 2),
                torch.ones(2),
                confidence_weight=1.5,
            )

    def test_joint_novel_mass_selection_prefers_novel_subspace(self):
        known_logits = torch.tensor(
            [[5.0, 0.0], [5.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
        )
        novel_logits = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [5.0, 5.0], [4.0, 4.0]]
        )
        mask = select_joint_candidates(
            known_logits, novel_logits, ratio=0.5, mode="novel_mass"
        )
        self.assertEqual(mask.sum().item(), 2)
        self.assertTrue(mask[2].item())
        self.assertTrue(mask[3].item())

    def test_joint_novel_mass_weights_require_novel_logits(self):
        with self.assertRaises(ValueError):
            compute_joint_candidate_weights(
                torch.zeros(4, 2), ratio=0.5, mode="novel_mass"
            )

    def test_consensus_selection_requires_multiple_risk_signals(self):
        logits = torch.tensor(
            [
                [5.0, 0.0],
                [0.0, 0.0],
                [4.0, 0.0],
                [0.1, 0.1],
                [2.0, 2.0],
                [3.5, 0.0],
                [0.2, 0.2],
                [6.0, 0.0],
            ]
        )
        uncertainty = torch.tensor([0.0, 0.9, 0.1, 0.8, 0.95, 0.1, 0.85, 0.0])

        mask = select_discovery_candidates(logits, uncertainty, ratio=0.25, mode="consensus")

        self.assertLessEqual(mask.sum().item(), 2)
        self.assertTrue(mask[1].item() or mask[3].item() or mask[4].item() or mask[6].item())
        self.assertFalse(mask[0].item())

    def test_distance_consensus_selection_uses_known_prototypes(self):
        logits = torch.tensor(
            [[5.0, 0.0], [4.0, 0.0], [0.1, 0.1], [3.0, 0.0]]
        )
        features = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.8, 0.2], [-1.0, 0.0]]
        )
        prototypes = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        mask = select_discovery_candidates(
            logits,
            ratio=0.25,
            mode="prototype_distance",
            features=features,
            prototypes=prototypes,
        )
        self.assertEqual(mask.sum().item(), 1)
        self.assertTrue(mask[3].item())

    def test_neighbor_filter_keeps_candidates_with_selected_neighbors(self):
        mask = torch.tensor([True, True, False, True, False])
        features = torch.tensor(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.8, 0.2],
                [0.0, 1.0],
                [0.1, 0.9],
            ]
        )

        filtered, agreement = filter_discovery_candidates_by_neighbors(
            mask,
            features,
            k=2,
            min_votes=1,
        )

        self.assertTrue(filtered[0].item())
        self.assertTrue(filtered[1].item())
        self.assertFalse(filtered[3].item())
        self.assertGreater(agreement, 0.0)

    def test_soft_candidate_weights_are_bounded_and_nonuniform(self):
        logits = torch.tensor(
            [
                [5.0, 0.0],
                [0.0, 0.0],
                [4.0, 0.0],
                [0.1, 0.1],
            ]
        )
        features = torch.tensor(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
                [0.1, 0.9],
            ]
        )
        mask, weights, _ = compute_discovery_candidate_weights(
            logits,
            features=features,
            ratio=0.5,
            mode="entropy",
            neighbor_k=2,
        )

        self.assertEqual(mask.sum().item(), 2)
        self.assertTrue(torch.all(weights >= 0.0))
        self.assertTrue(torch.all(weights <= 1.0))
        self.assertTrue(torch.all(weights[~mask] == 0.0))
        self.assertGreater(weights[mask].max().item(), weights[mask].min().item())


class AutoClusterSelectionTest(unittest.TestCase):
    def test_auto_k_search_respects_bounds_above_twenty(self):
        rng = np.random.default_rng(123)
        centers = rng.normal(size=(22, 4)) * 5.0
        features = np.concatenate(
            [center + rng.normal(scale=0.05, size=(4, 4)) for center in centers],
            axis=0,
        ).astype(np.float32)
        _, diagnostics = evaluate_cluster_candidates(
            features,
            max_clusters=22,
            selection="silhouette",
            n_init=1,
            stability_repeats=1,
        )
        self.assertEqual(diagnostics[-1]["k"], 22)

    def test_auto_k_gmm_bic_returns_model_selection_diagnostics(self):
        rng = np.random.default_rng(321)
        features = np.concatenate(
            [rng.normal(loc=center, scale=0.2, size=(30, 3)) for center in (-3.0, 3.0)],
            axis=0,
        ).astype(np.float32)
        selected, diagnostics = evaluate_cluster_candidates(
            features,
            max_clusters=4,
            selection="gmm_bic",
            n_init=1,
            stability_repeats=1,
        )
        self.assertGreaterEqual(selected, 2)
        self.assertTrue(all("gmm_bic" in row for row in diagnostics))


class PrototypeRefreshTest(unittest.TestCase):
    def test_kmeans_refresh_completes_with_single_init(self):
        class DummyStudent(torch.nn.Module):
            def forward(self, images):
                return {
                    "features": images,
                    "logits": torch.zeros(images.size(0), 2),
                    "uncertainty": torch.zeros(images.size(0)),
                }

        class DummyHead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.prototypes = torch.nn.Parameter(torch.zeros(3, 2))

        generator = torch.Generator().manual_seed(7)
        features = torch.randn(12, 2, generator=generator)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                features,
                torch.zeros(12, dtype=torch.long),
                torch.arange(12, dtype=torch.long),
            ),
            batch_size=4,
        )
        head = DummyHead()
        stats = initialize_novel_head_kmeans(
            head,
            DummyStudent(),
            loader,
            torch.device("cpu"),
            num_novel=3,
            seed=7,
            n_init=1,
        )
        self.assertEqual(stats["samples"], 12)
        self.assertTrue(torch.isfinite(head.prototypes).all())
        self.assertEqual(tuple(head.prototypes.shape), (3, 2))


class CalibrationTest(unittest.TestCase):
    def test_open_threshold_maximizes_unknown_rejection_at_known_coverage(self):
        scores = np.array([0.1, 0.2, 0.7, 0.8, 0.3, 0.4, 0.5, 0.9])
        is_known = np.array([True, True, True, True, False, False, False, False])
        threshold, report = calibrate_open_threshold(
            scores, is_known, "known_coverage", target_known_coverage=0.75
        )
        self.assertAlmostEqual(report["known_accept_rate"], 0.75)
        self.assertAlmostEqual(report["unknown_reject_rate"], 0.25)
        self.assertAlmostEqual(report["target_known_coverage"], 0.75)
        self.assertAlmostEqual(threshold, 0.7)

    def test_open_threshold_balances_known_acceptance_and_unknown_rejection(self):
        scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0])
        is_known = np.array([True, True, True, False, False, False])
        threshold, report = calibrate_open_threshold(scores, is_known, "balanced_accuracy")
        self.assertGreaterEqual(threshold, 0.3)
        self.assertLess(threshold, 0.8)
        self.assertAlmostEqual(report["known_accept_rate"], 1.0)
        self.assertAlmostEqual(report["unknown_reject_rate"], 1.0)

    def test_known_coverage_threshold_uses_known_scores_only(self):
        scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
        threshold, report = calibrate_coverage_threshold(scores, target_known_coverage=0.8)
        self.assertGreaterEqual(threshold, 0.3)
        self.assertLess(threshold, 0.9)
        self.assertAlmostEqual(report["target_known_coverage"], 0.8)
        self.assertGreaterEqual(report["known_accept_rate"], 0.8)

    def test_known_coverage_threshold_rejects_invalid_target(self):
        with self.assertRaises(ValueError):
            calibrate_coverage_threshold(np.array([0.1, 0.2]), target_known_coverage=0.0)

    def test_class_conditional_thresholds_fallback_for_small_classes(self):
        thresholds = calibrate_class_thresholds(
            np.array([1.0, 2.0, 10.0, 12.0]),
            np.array([0, 0, 1, 1]),
            num_classes=3,
            percentile=50.0,
            min_samples=3,
        )
        self.assertTrue(np.allclose(thresholds, np.array([6.0, 6.0, 6.0])))

    def test_shrunk_class_thresholds_interpolate_between_class_and_global(self):
        from novel_discovery.pipeline import calibrate_shrunk_class_thresholds

        scores = np.array([1.0, 2.0, 3.0, 10.0, 12.0, 14.0])
        classes = np.array([0, 0, 0, 1, 1, 1])
        thresholds = calibrate_shrunk_class_thresholds(
            scores,
            classes,
            num_classes=2,
            percentile=50.0,
            min_samples=1,
            shrinkage_kappa=3.0,
        )
        # The class quantiles are [2, 12] and the global quantile is 6.5.
        # Shrinkage must move each class threshold toward the global value.
        self.assertTrue(np.all(thresholds > np.array([2.0, 6.5])))
        self.assertTrue(np.all(thresholds < np.array([6.5, 12.0])))

    def test_shrunk_class_thresholds_limits_match_known_policies(self):
        from novel_discovery.pipeline import (
            calibrate_class_thresholds,
            calibrate_shrunk_class_thresholds,
        )

        scores = np.array([1.0, 2.0, 3.0, 10.0, 12.0, 14.0])
        classes = np.array([0, 0, 0, 1, 1, 1])
        direct = calibrate_class_thresholds(
            scores, classes, num_classes=2, percentile=50.0, min_samples=1
        )
        zero_kappa = calibrate_shrunk_class_thresholds(
            scores,
            classes,
            num_classes=2,
            percentile=50.0,
            min_samples=1,
            shrinkage_kappa=0.0,
        )
        large_kappa = calibrate_shrunk_class_thresholds(
            scores,
            classes,
            num_classes=2,
            percentile=50.0,
            min_samples=1,
            shrinkage_kappa=1e9,
        )
        np.testing.assert_allclose(zero_kappa, direct)
        np.testing.assert_allclose(large_kappa, np.full(2, 6.5), atol=1e-6)

    def test_shrunk_class_thresholds_rejects_invalid_kappa_and_classes(self):
        from novel_discovery.pipeline import calibrate_shrunk_class_thresholds

        with self.assertRaises(ValueError):
            calibrate_shrunk_class_thresholds(
                np.array([1.0]),
                np.array([0]),
                num_classes=1,
                shrinkage_kappa=-1.0,
            )
        with self.assertRaises(ValueError):
            calibrate_shrunk_class_thresholds(
                np.array([1.0]),
                np.array([1]),
                num_classes=1,
            )

    def test_calibration_diagnostics_reports_ece(self):
        result = calibration_diagnostics(
            np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]]),
            np.array([0, 1, 1]),
            num_bins=5,
        )

        self.assertGreaterEqual(result["ece"], 0.0)
        self.assertEqual(sum(item["count"] for item in result["bins"]), 3)

    def test_react_energy_score_requires_and_uses_react_output(self):
        outputs = {
            "entropy": np.array([0.1, 0.2]),
            "epistemic": np.zeros(2),
            "aleatoric": np.zeros(2),
            "probs": np.array([[0.9, 0.1], [0.6, 0.4]]),
            "features": np.zeros((2, 2), dtype=np.float32),
        }
        with self.assertRaises(ValueError):
            compute_open_score(outputs, score_mode="react_energy")
        outputs["react_energy"] = np.array([1.2, 2.3])
        score, _ = compute_open_score(outputs, score_mode="react_energy")
        np.testing.assert_allclose(score, outputs["react_energy"])


class DiscoveryReportTest(unittest.TestCase):
    def test_pu_unknown_feature_margin_has_nonzero_loss_and_gradient(self):
        known_features = torch.tensor([[-1.0, 0.0]], dtype=torch.float32)
        unlabeled_features = torch.tensor(
            [[1.0, 0.5]], dtype=torch.float32, requires_grad=True
        )
        known_prototypes = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

        loss = pu_unknown_feature_margin_loss(
            known_features,
            unlabeled_features,
            known_prototypes,
            known_prior=0.5,
            similarity_margin=0.2,
        )
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertIsNotNone(unlabeled_features.grad)
        self.assertGreater(unlabeled_features.grad.norm().item(), 0.0)

    def test_labeled_knn_support_downranks_known_class_consensus(self):
        outputs = {
            "features": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        }
        bank = {
            "features": np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]], dtype=np.float32),
            "labels": np.array([0, 0, 1]),
        }
        attach_knn_distances(outputs, bank, k=2)
        self.assertGreater(outputs["knn_class_support"][0], outputs["knn_class_support"][1])
        score = candidate_purification_score(outputs, "knn_support")
        self.assertGreater(score[1], score[0])

    def test_open_validation_purification_metrics(self):
        outputs = {"is_known": np.array([True, False, False, True])}
        report = evaluate_candidate_purification(
            outputs,
            np.array([True, True, True, False]),
            np.array([False, True, True, False]),
        )
        self.assertAlmostEqual(report["before"]["known_contamination"], 1 / 3)
        self.assertAlmostEqual(report["after"]["unknown_precision"], 1.0)

    def test_candidate_purification_keeps_highest_risk_only(self):
        outputs = {
            "entropy": np.array([0.1, 0.5, 0.9, 0.2]),
            "epistemic": np.zeros(4),
            "head_uncertainty": np.zeros(4),
            "probs": np.full((4, 2), 0.5),
        }
        mask, report = purify_candidate_mask(
            outputs,
            np.array([False, True, True, True]),
            mode="entropy",
            keep_ratio=2 / 3,
        )
        self.assertEqual(mask.sum(), 2)
        self.assertTrue(mask[2])
        self.assertEqual(report["removed_count"], 1)

    def test_classwise_purification_ranks_only_inside_candidate_pool(self):
        outputs = {
            "entropy": np.zeros(6),
            "head_uncertainty": np.array([0.1, 100.0, 0.9, 0.2, 100.0, 0.8]),
            "logits": np.array(
                [
                    [3.0, 0.0],
                    [3.0, 0.0],
                    [3.0, 0.0],
                    [0.0, 3.0],
                    [0.0, 3.0],
                    [0.0, 3.0],
                ]
            ),
        }
        candidate_mask = np.array([True, False, True, True, False, True])
        scores = candidate_purification_score(
            outputs,
            "head_uncertainty_classwise",
            candidate_mask=candidate_mask,
        )
        self.assertEqual(scores[1], 0.0)
        self.assertEqual(scores[4], 0.0)
        self.assertGreater(scores[2], scores[0])
        self.assertGreater(scores[5], scores[3])

    def test_feature_rejector_cluster_candidate_mode_preserves_count(self):
        outputs = {
            "feature_rejector_score": np.array([0.9, 0.8, 0.7, 0.6, 0.5]),
        }
        detector_mask = np.array([False, True, False, True, False])
        selected = select_cluster_candidate_mask(
            outputs, detector_mask, mode="feature_rejector_rank"
        )
        self.assertEqual(int(selected.sum()), int(detector_mask.sum()))
        self.assertTrue(
            np.array_equal(selected, np.array([True, True, False, False, False]))
        )

    def test_run_discovery_reports_candidate_pool_purity(self):
        outputs = {
            "entropy": np.array([0.1, 0.2, 2.0, 2.2, 2.1, 0.15], dtype=float),
            "epistemic": np.zeros(6, dtype=float),
            "aleatoric": np.zeros(6, dtype=float),
            "expected_entropy": np.zeros(6, dtype=float),
            "head_uncertainty": np.zeros(6, dtype=float),
            "odin_msp": np.zeros(6, dtype=float),
            "probs": np.array(
                [
                    [0.9, 0.1],
                    [0.8, 0.2],
                    [0.5, 0.5],
                    [0.4, 0.6],
                    [0.45, 0.55],
                    [0.7, 0.3],
                ],
                dtype=float,
            ),
            "logits": np.array(
                [
                    [2.0, 0.0],
                    [1.5, 0.0],
                    [0.1, 0.2],
                    [0.2, 0.1],
                    [0.0, 0.3],
                    [1.0, 0.2],
                ],
                dtype=float,
            ),
            "features": np.array(
                [
                    [1.0, 0.0],
                    [0.9, 0.1],
                    [0.0, 1.0],
                    [0.1, 0.9],
                    [0.2, 0.8],
                    [0.8, 0.2],
                ],
                dtype=np.float32,
            ),
            "projections": np.array(
                [
                    [1.0, 0.0],
                    [0.9, 0.1],
                    [0.0, 1.0],
                    [0.1, 0.9],
                    [0.2, 0.8],
                    [0.8, 0.2],
                ],
                dtype=np.float32,
            ),
            "labels": np.array([0, 1, -1, -1, -1, 1]),
            "raw_labels": np.array([0, 1, 10, 11, 10, 1]),
            "is_known": np.array([1, 1, 0, 0, 0, 1]),
        }

        report, _, _, detail = run_discovery(
            outputs,
            threshold=1.0,
            num_novel=2,
            score_mode="entropy_only",
            cluster_k="oracle",
        )

        self.assertEqual(report["cluster_candidate_count"], 3)
        self.assertEqual(report["cluster_true_unknown_count"], 3)
        self.assertEqual(report["cluster_false_reject_count"], 0)
        self.assertTrue(math.isclose(report["cluster_candidate_purity"], 1.0))
        self.assertIn("cluster_all_unknown_oracle_nmi", report)
        self.assertIn("cluster_candidate_unknown_oracle_nmi", report)
        self.assertEqual(report["cluster_k"], 2)
        self.assertIn("unknown_reject_rate", report)
        self.assertIsNotNone(detail["pred_cluster"])
        self.assertTrue(np.all(detail["pred_cluster"][2:5] >= 0))

    def test_run_discovery_can_skip_clustering(self):
        outputs = {
            "entropy": np.array([0.1, 0.2, 2.0, 2.2]),
            "epistemic": np.zeros(4),
            "aleatoric": np.zeros(4),
            "probs": np.array([[0.9, 0.1], [0.8, 0.2], [0.5, 0.5], [0.4, 0.6]]),
            "logits": np.array([[2.0, 0.0], [1.5, 0.0], [0.1, 0.2], [0.2, 0.1]]),
            "features": np.eye(4, dtype=np.float32),
            "projections": np.eye(4, dtype=np.float32),
            "labels": np.array([0, 1, -1, -1]),
            "raw_labels": np.array([0, 1, 10, 11]),
            "is_known": np.array([1, 1, 0, 0]),
            "feature_rejector_score": np.array([0.3, 0.4, 1.2, 1.4]),
            "known_support_score": np.array([0.1, 0.2, 0.8, 0.9]),
        }
        report, _, _, detail = run_discovery(
            outputs,
            threshold=1.0,
            num_novel=2,
            score_mode="entropy_only",
            enable_clustering=False,
        )

        self.assertTrue(report["clustering_skipped"])
        self.assertIsNone(detail["pred_cluster"])
        np.testing.assert_allclose(
            detail["feature_rejector_score"], outputs["feature_rejector_score"]
        )
        np.testing.assert_allclose(
            detail["known_support_score"], outputs["known_support_score"]
        )
        self.assertNotIn("cluster_candidate_count", report)

    def test_run_discovery_separates_classifier_accuracy_from_rejection(self):
        outputs = {
            "entropy": np.array([0.1, 2.0, 0.2]),
            "epistemic": np.zeros(3),
            "aleatoric": np.zeros(3),
            "probs": np.array([[0.9, 0.1], [0.6, 0.4], [0.8, 0.2]]),
            "logits": np.array([[2.0, 0.0], [1.2, 0.0], [1.5, 0.0]]),
            "features": np.eye(3, dtype=np.float32),
            "projections": np.eye(3, dtype=np.float32),
            "labels": np.array([0, 0, 1]),
            "raw_labels": np.array([0, 0, 1]),
            "is_known": np.array([1, 1, 1]),
        }
        report, _, _, _ = run_discovery(
            outputs,
            threshold=1.0,
            num_novel=1,
            score_mode="entropy_only",
            enable_clustering=False,
        )

        # The second known sample is rejected but its class prediction is
        # correct.  Rejection must not lower ordinary known-class accuracy.
        self.assertEqual(report["known_class_correct_all_known"], 2)
        self.assertAlmostEqual(report["known_class_accuracy_all_known"], 2 / 3)
        self.assertAlmostEqual(report["accepted_correct_fraction_of_all_known"], 1 / 3)


if __name__ == "__main__":
    unittest.main()

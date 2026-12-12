from scripts.audit_resnet50_teacher_candidate import candidate_gates


def _metrics(*, accuracy=0.7, nll=1.0, within=0.2, scatter=0.4, purity=0.6, hit=0.9):
    return {
        "accuracy": accuracy,
        "nll": nll,
        "geometry": {
            "normalized_within_cosine_distance_mean": within,
            "normalized_between_total_scatter_ratio": scatter,
        },
        "neighbors": {"macro_purity_at_5": purity, "hit_at_5": hit},
    }


def test_candidate_gates_pass_only_if_every_registered_metric_passes():
    control = _metrics()
    assert all(candidate_gates(_metrics(accuracy=0.71), control).values())

    failing = _metrics(accuracy=0.71, purity=0.57)
    gates = candidate_gates(failing, control)
    assert not gates["macro_purity_at_5_regression_at_most_0_02"]
    assert not all(gates.values())


def test_candidate_gates_use_registered_noninferiority_boundaries():
    control = _metrics()
    candidate = _metrics(accuracy=0.71, nll=1.02, within=0.22,
                         scatter=0.38, purity=0.58, hit=0.88)
    assert all(candidate_gates(candidate, control).values())

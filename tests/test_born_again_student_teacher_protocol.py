from __future__ import annotations

from scripts import run_born_again_ce_student_teacher as runner


def test_born_again_recipes_disable_all_auxiliary_losses_and_match_g1():
    g0, g1_ce, g1_kd = runner.build_recipes()
    runner._validate_recipe(g0, "teacher")
    runner._validate_recipe(g1_ce, "student", 0.0)
    runner._validate_recipe(g1_kd, "student", 1.0)
    ce = {k: v for k, v in vars(g1_ce).items() if k not in {"alpha_kd", "work_dir", "student_ckpt"}}
    kd = {k: v for k, v in vars(g1_kd).items() if k not in {"alpha_kd", "work_dir", "student_ckpt"}}
    assert ce == kd
    assert g0.alpha_unc == 0.0
    assert g0.teacher_ema_decay == 0.0
    assert g1_ce.alpha_kd == 0.0
    assert g1_kd.alpha_kd == 1.0
    assert g1_ce.audit_loss_gradients and g1_kd.audit_loss_gradients
    for args in (g0, g1_ce, g1_kd):
        assert all(
            value == 0.0
            for key, value in vars(args).items()
            if key.startswith("alpha_") and key != "alpha_kd"
        )


def test_born_again_path_guard_refuses_existing_output(tmp_path, monkeypatch):
    split = tmp_path / "split.json"
    protocol = tmp_path / "protocol.json"
    report = tmp_path / "report.json"
    run = tmp_path / "run"
    monkeypatch.setattr(runner, "SPLIT_PATH", split)
    monkeypatch.setattr(runner, "PROTOCOL_PATH", protocol)
    monkeypatch.setattr(runner, "REPORT_PATH", report)
    monkeypatch.setattr(runner, "RUN_DIRS", {"arm": run})
    run.mkdir()
    import pytest
    with pytest.raises(FileExistsError):
        runner._path_guard()

import json
import pytest
from scripts.run_stanford_dogs_sealed import dry_run


def test_dry_run_requires_frozen_manifest(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"status": "draft"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not frozen"):
        dry_run(tmp_path, manifest, tmp_path / "output", 1, "teacher.pt")

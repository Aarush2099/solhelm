from scripts import reproduce


def test_missing_section_and_sealed_path_fail_before_hashing(tmp_path, monkeypatch):
    import json

    manifest = json.loads(reproduce.MANIFEST_PATH.read_text(encoding="utf-8"))
    del manifest["phase7b_artifacts"]
    manifest["phase7b1_artifacts"] = [
        {"file_path": "data/raw/DST0445/example.csv", "sha256": "a" * 64}
    ]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(reproduce, "MANIFEST_PATH", path)
    _, _, errors = reproduce.verify_all_manifests()
    assert any("Incomplete manifest.json:phase7b_artifacts" in e for e in errors)
    assert any("Disallowed artifact" in e and "DST0445" in e for e in errors)


def test_builder_preserves_existing_directory(tmp_path, monkeypatch):
    import pytest
    from scripts import build_hf_space_bundle as builder

    monkeypatch.setattr(builder, "BUNDLE_DIR", tmp_path)
    marker = tmp_path / "keep"
    marker.write_text("existing")
    with pytest.raises(FileExistsError):
        builder.build_bundle()
    assert marker.read_text() == "existing"

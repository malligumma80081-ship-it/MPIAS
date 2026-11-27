
from backend.mlops.model_metadata import save_model_metadata


def test_save_model_metadata(tmp_path):
    model_file = tmp_path / "model.bin"
    model_file.write_bytes(b"research-model-placeholder")

    output = save_model_metadata(
        model_name="ann",
        version="ann-test-v1",
        model_path=str(model_file),
        metrics={"roc_auc": 0.80},
        dataset_version="synthetic-v1",
    )

    assert output.exists()
    assert "ann-test-v1_metadata.json" in output.name
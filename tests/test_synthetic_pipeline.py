"""End-to-end run on the synthetic dataset with a membrane marker (needs Cellpose; ~1 min on GPU)."""
import pytest

pytest.importorskip("cellpose")


def test_membrane_marker_pipeline(tmp_path):
    from cassini_seg.cli import main
    from cassini_seg.evaluate import evaluate
    from cassini_seg.synthetic import make_demo

    cfg = make_demo(str(tmp_path / "demo"))
    main(["run", "--config", cfg])
    r = evaluate(str(tmp_path / "demo"))
    assert r["registration_max_error_px"] < 1.0
    assert r["cell_recall"] > 0.95 and r["cell_precision"] > 0.95
    assert r["mean_iou_matched"] > 0.75
    assert r["foci_recall"] > 0.9 and r["foci_precision"] > 0.95
    assert r["foci_assignment_accuracy"] > 0.9
    assert r["cell_type_accuracy"] > 0.95

import json

import quality_gate


def _metrics_file(tmp_path, accuracy):
    p = tmp_path / "metrics.json"
    p.write_text(json.dumps({"accuracy": accuracy}))
    return str(p)


def test_gate_passes_above_threshold(tmp_path):
    assert quality_gate.main(["--metrics", _metrics_file(tmp_path, 0.95), "--threshold", "0.9"]) == 0


def test_gate_passes_on_equal(tmp_path):
    assert quality_gate.main(["--metrics", _metrics_file(tmp_path, 0.9), "--threshold", "0.9"]) == 0


def test_gate_fails_below_threshold(tmp_path):
    assert quality_gate.main(["--metrics", _metrics_file(tmp_path, 0.5), "--threshold", "0.9"]) == 1


def test_gate_error_on_missing_file(tmp_path):
    assert quality_gate.main(["--metrics", str(tmp_path / "nope.json"), "--threshold", "0.9"]) == 2

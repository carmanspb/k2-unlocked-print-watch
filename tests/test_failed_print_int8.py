"""Check the failed-print verifier and the actual unpacked release payload."""

import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models/failed_print/tools"))
from quantize import INT8_HASHES, check_int8, restore_activations


FP32_HASHES = {
    "bin": "e74ce1920c1dd9e82821a9ce5612ca5f775693433284afb16bf5cb2b01678a07",
    "param": "9aab1dea832e7fb84ab02bf831d0a41e57971698773dfecc296dbcad372541ba",
}


class QuantizationTests(unittest.TestCase):
    def test_replace_only_activations(self):
        raw = "conv_param_0 1.0 2.0 \nconv 7.0 \ngemm_0_param_1 1.0 \n"
        self.assertEqual(restore_activations(raw, {"conv": 3.25}),
                         raw.replace("7.0", "3.250000"))
        for scales in ({}, {"conv": 2, "extra": 3}):
            with self.assertRaises(ValueError):
                restore_activations(raw, scales)

    def test_reject_invalid_scores_and_changed_decisions(self):
        for value in (float("nan"), -1, 1.01, .74, .99):
            with self.assertRaises(ValueError):
                check_int8("red-failure.jpg", .802, value)
        with self.assertRaises(ValueError):
            check_int8("normal-benchy.jpg", .75, .026)
        check_int8("red-failure.jpg", .75, .826)


def verify_payloads(candidate, control):
    from verify_runtime import EXPECTED_SCORES, LICENSE_FILES, SOURCE

    test = unittest.TestCase()
    for root, precision in ((candidate, "int8"), (control, "fp32")):
        manifest = json.loads((root / "model-manifest.json").read_text())
        test.assertEqual(manifest["precision"], precision)
        test.assertEqual(manifest["model_id"], "failed-print")
        test.assertEqual(manifest["runtime_io"], {
            "input_blob": "in0", "output_blob": "out0", "output_type": "failure_probability"})
        test.assertEqual(manifest["contract"]["input_shape"], [1, 3, 360, 640])
        expected = {"failed-print.bin", "failed-print.param", "model-manifest.json"}
        expected.update(f"licenses/{name}" for name in LICENSE_FILES)
        test.assertEqual({str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}, expected)
        for name in LICENSE_FILES:
            test.assertEqual((root / "licenses" / name).read_bytes(), (SOURCE / "licenses" / name).read_bytes())
        for suffix in ("bin", "param"):
            file = root / f"failed-print.{suffix}"
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            test.assertEqual(manifest["assets"][file.name], {"bytes": file.stat().st_size, "sha256": digest})
            test.assertEqual(digest, (INT8_HASHES if precision == "int8" else FP32_HASHES)[suffix])
        if precision == "fp32":
            test.assertNotIn("quantization", manifest)
            continue
        gates = manifest["quantization"]
        test.assertEqual(gates["method"], "classifier-qat")
        test.assertEqual(gates["control_threshold"], .75)
        test.assertEqual(gates["threshold"], .67)
        test.assertEqual(gates["qat_onnx_sha256"],
                         "3da201f4c6902f21bf4f232d808298f84c4e9bacb55e4868c5fd641f1ef58a13")
        test.assertEqual(gates["decision_flips"], 0)
        test.assertEqual(set(gates["fixture_scores"]), set(EXPECTED_SCORES))
        test.assertEqual(gates["table_sha256"],
                         "9da95545a67fbae2223f225ff21a6c712e3da2d600d506170e1e82919b97d8f6")
        test.assertEqual(gates["config_sha256"],
                         hashlib.sha256((SOURCE / "classifier-qat.json").read_bytes()).hexdigest())
        test.assertEqual(manifest["assets"]["failed-print.bin"]["sha256"],
                         "c43a5809e1b989ba7e6e9ae7ca4e643759db4084ed68eed7137a087a52d38478")
        for name, expected_score in EXPECTED_SCORES.items():
            test.assertEqual(gates["fixture_scores"][name]["probability"] >= .67, expected_score >= .75)
    test.assertLess((candidate / "failed-print.bin").stat().st_size,
                    (control / "failed-print.bin").stat().st_size)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        verify_payloads(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        unittest.main()

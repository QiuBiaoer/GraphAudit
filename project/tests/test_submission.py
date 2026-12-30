import sys
from pathlib import Path
_P = str(Path(__file__).resolve().parents[1])
if _P not in sys.path:
    sys.path.insert(0, _P)
"""CSV evaluation and validation on the saved primary panel."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from graphaudit.submit import DEFAULT, centered_sq_S, evaluate, export_features, panel, read_submission


class SubmissionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = os.environ.get("GRAPHAUDIT_SCORES", str(DEFAULT))
        cls.labels, cls.rows = panel(cls.path)

    def test_external_demo(self):
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "features.csv"
            output = Path(tmp) / "external.csv"
            export_features(self.rows, archive)
            with archive.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 300)
            self.assertFalse({"run", "pct", "role", "dataset", "executed", "deep", "correct"} & rows[0].keys())
            with output.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["candidate_id", "score"])
                for r in reversed(rows):
                    writer.writerow([r["candidate_id"], float(r["sq_S"]) - float(r["base_sq_S"])])
            args = [sys.executable, "-B", "-m", "graphaudit.submit", "--scores", self.path]
            result = json.loads(subprocess.check_output([*args, str(output)]))
            self.assertEqual(result, json.loads(subprocess.check_output([*args, "--demo"])))
            self.assertAlmostEqual(result["macro_rates"]["auc"], 0.8314583333333333)
            self.assertEqual(result["counts"]["false_accept"], 40)
            self.assertEqual(result["counts"]["false_reject"], 7)
            self.assertEqual(result["counts"]["correct_only_pass"], 74)

    def test_bad_submissions(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "bad.csv"
            for text in ("id,score\na,1", "candidate_id,score\na,0\na,1", "candidate_id,score\nb,nan",
                         "candidate_id,score\na,0,1"):
                file.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_submission(file)
        scores = {k: centered_sq_S(v) for k, v in self.rows.items()}
        scores.popitem()
        with self.assertRaises(ValueError):
            evaluate(self.labels, scores)
        scores["extra"] = 1.0
        with self.assertRaises(ValueError):
            evaluate(self.labels, scores)

    def test_order_and_ties(self):
        result = evaluate(self.labels, {token: 0.0 for token in reversed(self.rows)})
        self.assertEqual(result["macro_rates"]["auc"], 0.5)
        self.assertEqual(result["counts"]["both_pass"], 120)
        self.assertEqual(result["counts"]["false_reject"], 0)


if __name__ == "__main__":
    unittest.main()

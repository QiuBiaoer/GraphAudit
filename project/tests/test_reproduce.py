"""End-to-end tests for main-table reproduction, dataset fixtures, and external updater audit."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphaudit.datasets import edit_edges, load_config, load_split, make_synthetic_graph
from reproduce import run_reproduction
from evaluate_updater import score_manifest, summarize


class ReproductionTests(unittest.TestCase):
    def test_reproduce_main_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "reproduce"
            summary = run_reproduction(out)
            self.assertEqual(summary["status"], "PASS")
            self.assertAlmostEqual(summary["primary_contrast"]["delta"], 0.093125, places=12)
            self.assertGreater(summary["primary_contrast"]["ci_95_low"], 0.04)
            self.assertEqual(summary["ft20_100pct_reversals_edited"], 120)
            self.assertEqual(summary["ft20_100pct_reversals_fixed"], 48)
            self.assertEqual(summary["target_cosine_fa_fr"], [58, 5])
            self.assertEqual(summary["l1_test_fa_fr"], [101, 9])
            for fn in ("table2b_reversals.csv", "table3_main_scores.csv",
                       "table4_sensitivity.csv", "table8_decisions.csv", "summary.json"):
                self.assertTrue((out / fn).is_file())

    def test_config_and_splits(self):
        cfg = load_config()
        self.assertEqual(tuple(cfg["datasets"]), ("cora", "citeseer", "photo"))
        for ds, n in (("cora", 2708), ("citeseer", 3327), ("photo", 7487)):
            sp = load_split(ds)
            self.assertEqual(sp["n"], n)
            self.assertEqual(len(sp["tr"]), int(0.8 * n))
            self.assertEqual(len(sp["te"]), int(0.2 * n))

    def test_synthetic_graph_and_edge_edit(self):
        g = make_synthetic_graph(num_nodes=60, num_features=8, num_classes=3, seed=7)
        deleted = g["train_ids"][:6]
        edited = edit_edges(g["edge_index"], len(g["y"]), deleted)
        deleted_set = set(deleted.tolist())
        self.assertTrue(all(int(u) not in deleted_set and int(v) not in deleted_set for u, v in edited.T))

    def test_evaluate_updater_cli_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            p = np.array([[0.4, 0.6], [0.5, 0.5], [0.3, 0.7], [0.7, 0.3], [0.2, 0.8],
                          [0.1, 0.9], [0.2, 0.8], [0.9, 0.1], [0.4, 0.6], [0.7, 0.3]])
            common = dict(base=p, reference1=p[:, ::-1], reference2=p[:, ::-1],
                          train=np.arange(8), test=np.arange(8, 10), requested=np.array([0]))
            np.savez(d / "wrong.npz", candidate=p, **common)
            np.savez(d / "correct.npz", candidate=p[:, ::-1], **common)
            manifest = d / "manifest.csv"
            lines = ["graph,job,role,percent,file\n"]
            for i in range(20):
                lines.append(f"fixture,{i},cal,0,correct.npz\n")
            for i in range(20, 30):
                lines.append(f"fixture,{i},test,0,correct.npz\n")
                lines.append(f"fixture,{i},test,100,wrong.npz\n")
            manifest.write_text("".join(lines), encoding="utf-8")
            scored = score_manifest(manifest)
            res = summarize(scored, rule="cos_S")
            self.assertAlmostEqual(res["macro"]["auc"], 1.0, places=12)


if __name__ == "__main__":
    unittest.main()

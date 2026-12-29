import csv
import json
import tempfile
import unittest
from pathlib import Path
from platecheck.core import (baseline, benchmark, features, fit_model, grouped_split,
                             metrics, read_labels, read_wells, simulate)
from platecheck.cli import main

class PlateCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.data=self.root/"data"
        simulate(self.data,42,16,8)
    def tearDown(self):
        self.tmp.cleanup()
    def test_reproducibility(self):
        other=self.root/"other"
        simulate(other,42,16,8)
        for name in ("measurements.csv","labels.csv"):
            self.assertEqual((self.data/name).read_bytes(),(other/name).read_bytes())
    def test_counts_and_schema(self):
        plates=read_wells(self.data/"measurements.csv")
        labels=read_labels(self.data/"labels.csv")
        self.assertEqual(len(plates),128)
        self.assertEqual(set(plates),set(labels))
        self.assertTrue(all(len(wells)==96 for wells in plates.values()))
    def test_features_exclude_sample_data(self):
        wells=next(iter(read_wells(self.data/"measurements.csv").values()))
        from dataclasses import replace
        altered=[replace(w,value=999) if w.role=="sample" else w for w in wells]
        self.assertEqual(features(wells),features(altered))
    def test_group_split_no_overlap(self):
        groups=["a","a","b","b","c","c","d","d"]
        train,test=grouped_split(groups)
        self.assertEqual(len(train)+len(test),8)
        self.assertFalse({groups[i] for i in train}&{groups[i] for i in test})
    def test_invalid_duplicate_coordinate(self):
        p=self.data/"measurements.csv"
        lines=p.read_text().splitlines()
        lines[2]=lines[1]
        p.write_text("\n".join(lines)+"\n")
        with self.assertRaisesRegex(ValueError,"96 distinct"):
            read_wells(p)
    def test_invalid_nonfinite(self):
        p=self.data/"measurements.csv"
        lines=p.read_text().splitlines()
        lines[1]=lines[1].rsplit(",",1)[0]+",nan"
        p.write_text("\n".join(lines)+"\n")
        with self.assertRaisesRegex(ValueError,"Invalid reading"):
            read_wells(p)
    def test_duplicate_label_rejected(self):
        p=self.data/"labels.csv"
        lines=p.read_text().splitlines()
        with p.open("a") as f:
            f.write(lines[1]+"\n")
        with self.assertRaisesRegex(ValueError,"duplicate"):
            read_labels(p)
    def test_metric_counts(self):
        m=metrics([0,0,1,1],[0,1,1,1])
        self.assertEqual((m["tn"],m["fp"],m["tp"],m["fn"]),(1,1,2,0))
        self.assertAlmostEqual(m["balanced_accuracy"],.75)
    def test_missing_metric_defined(self):
        self.assertIsNone(metrics([0,0],[0,0])["recall"])
    def test_model_basic_separation(self):
        x=[(-2.0,),(-1.0,),(1.0,),(2.0,)]
        mod=fit_model(x,[0,0,1,1])
        self.assertLess(mod.probability((-2.0,)),.5)
        self.assertGreater(mod.probability((2.0,)),.5)
    def test_benchmark_reproducible_and_complete(self):
        a,p=benchmark(self.data)
        b,q=benchmark(self.data)
        self.assertEqual(a,b)
        self.assertEqual(p,q)
        self.assertFalse(set(a["train_batches"])&set(a["holdout_batches"]))
        self.assertEqual(len(p),a["holdout_plates"])
        for key in ("baseline","logistic_regression"):
            m=a[key]
            self.assertEqual(m["n"],sum(m[k] for k in ("tp","tn","fp","fn")))
    def test_cli_end_to_end(self):
        out=self.root/"report"
        main(["benchmark","--input",str(self.data),"--out",str(out)])
        for name in ("REPORT.md","metrics.json","benchmark.svg","holdout_predictions.csv"):
            self.assertTrue((out/name).stat().st_size)
        self.assertIn("Synthetic",json.loads((out/"metrics.json").read_text())["data_notice"])

if __name__=="__main__":
    unittest.main()

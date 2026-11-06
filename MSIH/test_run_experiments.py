"""批量实验调度测试：使用模拟结果，不启动 GPU 实验。"""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import run_experiments as batch


def result_files(directory, job, expected, value=0.5):
    directory.mkdir(parents=True, exist_ok=True)
    run = {"fingerprint": expected, "fold": job[1], "seed": 2024,
           "config": {"CODE_LEN": job[2], "EPOCHS_SELECT": batch.epochs(job)}}
    result = {"fingerprint": expected, "fold": job[1], "bits": job[2],
              "epoch": batch.epochs(job), "topk": 50}
    counts = {"overall": 4000, "seen_semantics": 3500, "unseen_semantics": 2000,
              "pure_seen": 2000, "pure_unseen": 500, "mixed": 1500}
    for direction in ("I2T", "T2I"):
        result[direction] = {name: {"map": value, "queries": count, "zero_positive_queries": 0}
                             for name, count in counts.items()}
    batch.write_json(directory / "run.json", run)
    batch.write_json(directory / "metrics.json", result)
    (directory / "last.pt").write_bytes(b"simulated checkpoint")
    (directory / "hash_codes.npz").write_bytes(b"simulated codes")


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix=".batch-test-", dir=batch.PROJECT)
        self.addCleanup(self.tmp.cleanup)
        self.args = SimpleNamespace(output=Path(self.tmp.name), features_root=Path("/home/gmn/datasets/features"),
                                    splits_root=Path("/home/gmn/datasets/processed"))
        self.expected = {"metadata": "a", "fold": "b", "labels": "c"}

    def test_matrix_and_gpu(self):
        selected = batch.jobs()
        self.assertEqual(len(selected), 45)
        self.assertEqual(len(set(selected)), 45)
        for job in selected:
            cmd = batch.command(self.args, job)
            self.assertEqual(cmd[cmd.index("--device") + 1], "cuda:1")
            self.assertEqual(cmd[cmd.index("--epochs") + 1], "100" if job[0] == "coco2017" else "10")

    def test_incomplete_or_invalid_results_are_not_skipped(self):
        job = ("nuswide", 1, 8)
        directory = self.args.output / batch.job_name(job)
        result_files(directory, job, self.expected)
        self.assertTrue(batch.complete(directory, job, self.expected))
        result = batch.read_json(directory / "metrics.json")
        result["I2T"]["overall"]["map"] = float("nan")
        batch.write_json(directory / "metrics.json", result)
        self.assertFalse(batch.complete(directory, job, self.expected))
        result_files(directory, job, self.expected)
        self.assertFalse(batch.complete(directory, job, {"metadata": "changed"}))
        (directory / "hash_codes.npz").unlink()
        self.assertFalse(batch.complete(directory, job, self.expected))

    def test_completed_job_skipped(self):
        job = ("mirflickr", 1, 8)
        result_files(self.args.output / batch.job_name(job), job, self.expected)
        def never_run(*args):
            self.fail("Completed job was restarted")
        with contextlib.redirect_stdout(io.StringIO()):
            code = batch.run_jobs(self.args, [job], {batch.job_name(job): self.expected}, never_run)
        self.assertEqual(code, 0)

    def test_failures_continue_and_restart_resumes(self):
        selected = [("mirflickr", 1, 8), ("mirflickr", 1, 16)]
        expected = {batch.job_name(job): self.expected for job in selected}
        called = []
        def initial(cmd, log):
            job = selected[len(called)]
            called.append(cmd)
            if len(called) == 1:
                batch.write_json(log.parent / "run.json", {"interrupted": True})
                return 1
            result_files(log.parent, job, self.expected)
            return 0
        with contextlib.redirect_stdout(io.StringIO()):
            code = batch.run_jobs(self.args, selected, expected, initial)
        self.assertEqual(code, 1)
        self.assertEqual(len(called), 2)
        def retry(cmd, log):
            self.assertIn("--resume", cmd)
            result_files(log.parent, selected[0], self.expected)
            return 0
        with contextlib.redirect_stdout(io.StringIO()):
            code = batch.run_jobs(self.args, selected, expected, retry)
        self.assertEqual(code, 0)
        self.assertEqual(batch.read_json(self.args.output / "progress.json")["status"], "complete")

    def test_three_fold_summary(self):
        selected = [("mirflickr", fold, 8) for fold in (1, 2, 3)]
        for job in selected:
            result_files(self.args.output / batch.job_name(job), job, self.expected, value=job[1] / 10)
        batch.summarize(self.args.output, selected)
        with (self.args.output / "summary.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 12)
        self.assertAlmostEqual(float(rows[0]["mean"]), 0.2)
        self.assertAlmostEqual(float(rows[0]["std"]), 0.1)
        self.assertEqual(rows[0]["completed_folds"], "3")

    def test_interrupt_records_progress(self):
        job = ("mirflickr", 1, 8)
        def interrupted(*args):
            raise KeyboardInterrupt
        with contextlib.redirect_stdout(io.StringIO()):
            code = batch.run_jobs(self.args, [job], {batch.job_name(job): self.expected}, interrupted)
        self.assertEqual(code, 130)
        self.assertEqual(batch.read_json(self.args.output / "progress.json")["status"], "interrupted")


if __name__ == "__main__":
    unittest.main()

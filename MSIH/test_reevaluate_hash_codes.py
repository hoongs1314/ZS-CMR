"""验证作者 AP 公式、稳定并列排序及原 GZSL 指标回归。"""
import ast
from pathlib import Path
import unittest
import numpy as np
import torch
from reevaluate_hash_codes import evaluate, top_indices, ap_values
from gzsl_metrics import evaluate_direction

class ReevaluateTests(unittest.TestCase):
    def test_denominators(self):
        hits = torch.tensor([[True]*20 + [False]*30])
        old, author, _ = ap_values(hits, torch.tensor([100]))
        self.assertAlmostEqual(old[0], .4)
        self.assertAlmostEqual(author[0], 1.)

    def test_author_equivalence_and_regression(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(7)
        q = rng.choice([-1, 1], size=(30, 8)).astype(np.int8)
        g = rng.choice([-1, 1], size=(160, 8)).astype(np.int8)
        ql = np.eye(4, dtype=np.int64)[np.arange(30) % 4]
        gl = np.eye(4, dtype=np.int64)[np.arange(160) % 4]
        ql[::3, 0] = 1
        gl[::5, 0] = 1
        seen, unseen = np.array([0, 1]), np.array([2, 3])
        got = evaluate(q, g, ql, gl, seen, unseen, batch=7)
        old = evaluate_direction(q, g, ql, gl, seen, unseen)
        for k, v in old.items():
            self.assertAlmostEqual(v["map"], got["original_unified"][k]["map"], places=12)
        src = Path("mtils/utils.py").read_text()
        func = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)
                    and n.name == "calculate_top_map_cuda")
        scope = {"torch": torch, "calc_hamming_dist": lambda a,b: .5*(a.numel()-a@b.T)}
        exec(compile(ast.Module(body=[func], type_ignores=[]), "author_metric", "exec"), scope)
        def ref(qc,gc,qlab,glab):
            return float(scope["calculate_top_map_cuda"](
                *(torch.tensor(x,dtype=torch.float32) for x in [qc,gc,qlab,glab]),topk=50))
        for mode, cols in [("overall",np.arange(4)),("seen_semantics",seen),("unseen_semantics",unseen)]:
            mask = ql[:, cols].any(1)
            self.assertAlmostEqual(ref(q[mask],g,ql[mask][:,cols],gl[:,cols]),
                                   got["author_unified"][mode]["map"], places=6)
        qu,gu = ql[:,unseen].any(1),gl[:,unseen].any(1)
        for name,qmask,gmask in [("closed",~qu,~gu),("open",qu,gu)]:
            self.assertAlmostEqual(ref(q[qmask],g[gmask],ql[qmask],gl[gmask]),
                                   got["author_domain_approx"][name]["map"],places=6)
        scores = torch.tensor(q,dtype=torch.float32) @ torch.tensor(g,dtype=torch.float32).T
        expected=np.argsort(-scores.numpy(),axis=1,kind="stable")[:,:50]
        np.testing.assert_array_equal(top_indices(scores).numpy(),expected)
        zero = torch.zeros((2,50),dtype=torch.bool)
        self.assertTrue((ap_values(zero,torch.tensor([0,100]))[1]==0).all())

if __name__=="__main__":
    unittest.main()

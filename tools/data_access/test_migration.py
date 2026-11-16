"""迁移验证仅使用合成数据和临时源码快照，不训练或重抽正式划分。"""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[2]

class MigrationTests(unittest.TestCase):
    def test_original_and_migrated_evaluators_match_npz_and_mat(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            base=Path(tmp)
            old=base/'dataset_extra/zscmr_common/evaluate_codes.py'
            old.parent.mkdir(parents=True)
            shutil.copyfile(ROOT/'tools/data_access/legacy/zscmr_common/evaluate_codes.py',old)
            metrics=base/'ZS-CMR/MSIH/gzsl_metrics.py';metrics.parent.mkdir(parents=True)
            shutil.copyfile(ROOT/'methods/papers/MSIH/gzsl_metrics.py',metrics)
            splits=base/'splits';splits.mkdir()
            labels=np.array([[1,0],[0,1],[1,1],[1,0],[0,1],[1,1],[0,1]],dtype=np.uint8)
            np.save(splits/'labels_task.npy',labels)
            np.savez(splits/'fold_1.npz',query=[0,1,2],gallery=[3,4,5,6],seen_columns=[0],unseen_columns=[1])
            data={'query_rows':np.arange(3),'gallery_rows':np.arange(3,7)}
            rng=np.random.default_rng(2024)
            for subset,n in [('query',3),('gallery',4)]:
                for mod in ('image','text'):
                    values=rng.normal(size=(n,4)).astype('float32')
                    data[f'{subset}_{mod}_embeddings']=values
                    data[f'{subset}_{mod}_codes']=np.where(values>=0,1,-1)
            for suffix in ('npz','mat'):
                codes=base/('codes.'+suffix)
                if suffix=='npz':np.savez(codes,**data)
                else:savemat(codes,data)
                outputs=[]
                for label,script in [('old',old),('new',ROOT/'evaluation/legacy/evaluate_codes_legacy.py')]:
                    output=base/(label+'_'+suffix+'.json')
                    subprocess.run([sys.executable,'-B',str(script),'--codes',str(codes),'--splits',str(splits),
                                    '--fold','1','--output',str(output)],check=True,capture_output=True,text=True)
                    outputs.append(json.loads(output.read_text()))
                self.assertEqual(outputs[0],outputs[1])

    @unittest.skipUnless((ROOT/'methods/papers/Code_JFSE/run_full_experiments.py').exists(),'server-side JFSE orchestration required')
    def test_jfse_continuous_plan_is_read_only(self):
        # 当前完整训练入口已改为连续阶段，计划模式应只生成命令而不创建运行目录。
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            output=Path(tmp)/'new_run'
            result=subprocess.run(
                [sys.executable,'-B',str(ROOT/'methods/papers/Code_JFSE/run_full_experiments.py'),
                 '--plan','--datasets','mirflickr','--folds','1','--output',str(output)],
                check=True,capture_output=True,text=True)
            jobs=json.loads(result.stdout)
            self.assertEqual(len(jobs),1)
            self.assertFalse(output.exists())
            self.assertNotIn('--bits',jobs[0]['train'])
            self.assertIn('evaluation.evaluate_features',jobs[0]['evaluate'])
            self.assertIn(str(output/'mirflickr_fold1/embeddings.npz'),jobs[0]['evaluate'])

    @unittest.skipUnless((ROOT/'methods/papers/Code_JFSE/run_multibit.py').exists(),'historical JFSE orchestration required')
    def test_jfse_legacy_snapshot_resolves_evaluator(self):
        sys.path.insert(0,str(ROOT/'methods/papers/Code_JFSE'))
        try:
            import run_multibit as multi
            with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
                out=Path(tmp)
                multi.snapshot(out)
                relative='ZS-CMR/evaluation/legacy/evaluate_codes_legacy.py'
                self.assertTrue((out/'source'/relative).is_file())
                hashes=json.loads((out/'source_sha256.json').read_text())
                self.assertIn(relative,hashes)
                self.assertFalse(any(k.startswith('dataset_extra/') for k in hashes))
                subprocess.run([sys.executable,'-B',str(out/'source'/relative),'--help'],check=True,capture_output=True)
        finally:sys.path.pop(0)

if __name__=='__main__':unittest.main()

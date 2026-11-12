import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from tools.data_access.cli import build_plan, export_mat, validate_splits

class DataAccessTests(unittest.TestCase):
    def test_shared_jobs_deduplicated_and_ordered(self):
        jobs=build_plan(Path('/data'),['MDVAE','ZSDH_ACC','TZSHML'],['mirflickr'])
        self.assertEqual([j['kind'] for j in jobs],['global','mat','semantics','tzshml'])
        self.assertEqual(len(jobs[0]['models']),3)

    def fixture(self,p):
        y=np.zeros((10001,2),dtype=np.uint8);y[1:,0]=1;y[8001:,0]=0;y[8001:,1]=1
        np.save(p/'labels_task.npy',y);(p/'classes.json').write_text('{}')
        for f in (1,2,3):
            np.savez(p/f'fold_{f}.npz',train=np.arange(1,5001),query=np.arange(6001,10001),
                     gallery=np.arange(1,6001),eligible=np.arange(1,10001),seen_columns=[0],unseen_columns=[1])
        return y

    def test_split_validation_and_unseen_leak_rejected(self):
        with tempfile.TemporaryDirectory() as d, patch.dict('tools.data_access.cli.DATASETS',{'fixture':(10001,10000,2)}):
            p=Path(d);y=self.fixture(p)
            _,rows,_=validate_splits(p,'fixture');self.assertEqual(rows[0],1)
            y[1,1]=1;np.save(p/'labels_task.npy',y)
            with self.assertRaisesRegex(ValueError,'Seen/unseen'):validate_splits(p,'fixture')

    def test_mat_uses_compact_one_based_positions(self):
        from scipy.io import loadmat
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);rows=np.array([2,7,12]);np.save(p/'row_indices.npy',rows)
            for k in ('image','text','labels'):np.save(p/(k+'.npy'),np.ones((3,2),dtype='float32'))
            for f in (1,2,3):np.savez(p/f'fold_{f}.npz',train=[7],query=[12],gallery=[2,7],seen_columns=[0],unseen_columns=[1])
            export_mat(p,p,rows);m=loadmat(p/'dataset.mat')
            np.testing.assert_array_equal(m['fold1_train'].ravel(),[2])
            np.testing.assert_array_equal(m['row_indices'].ravel(),rows)

if __name__=='__main__':unittest.main()

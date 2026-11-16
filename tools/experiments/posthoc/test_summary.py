import itertools
import unittest
from .summarize import aggregate,METHODS,DATASETS,BITS,FIELDS

class SummaryTests(unittest.TestCase):
    def records(self):
        return [dict(method=m,dataset=d,fold=f,encoder=e,bits=b,directions={direction:{group:{k:f*.1 for k in FIELDS} for group in ['seen_semantics','unseen_semantics','harmonic']} for direction in ['I2T','T2I']})
                for m,d,f,e,b in itertools.product(METHODS,DATASETS,[1,2,3],['bihalf','sh'],BITS)]
    def test_three_fold_mean(self):
        result=aggregate(self.records());self.assertEqual(len(result),120)
        self.assertAlmostEqual(result[0]['directions']['I2T']['seen_semantics']['map_all'],.2)
    def test_missing_or_duplicate_rejected(self):
        rows=self.records()
        for values in [rows[:-1],rows+[rows[0]],rows[:-1]+[rows[0]]]:
            with self.assertRaises(ValueError):aggregate(values)
    def test_missing_metric_is_not_zero(self):
        rows=self.records();rows[0]['directions']['I2T']['unseen_semantics']['p50']=None
        means=aggregate(rows)
        first=next(r for r in means if (r['method'],r['dataset'],r['encoder'],r['bits'])==(rows[0]['method'],rows[0]['dataset'],rows[0]['encoder'],rows[0]['bits']))
        self.assertIsNone(first['directions']['I2T']['unseen_semantics']['p50'])
    def test_partial_keeps_only_complete_three_folds(self):
        rows=self.records();partial=rows[:-1]
        self.assertEqual(len(aggregate(partial,allow_partial=True)),119)
        self.assertEqual(len(aggregate(rows[:2],allow_partial=True)),0)
        with self.assertRaises(ValueError):aggregate(partial+[partial[0]],allow_partial=True)
if __name__=='__main__':unittest.main()

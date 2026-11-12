import itertools,json
import numpy as np
from continuous_metrics import score_row,evaluate_cosine
from gzsl_metrics import evaluate_direction_v11

def ordinary(rel):
 rel=np.array(rel);total=rel.sum();ranks=np.arange(1,len(rel)+1);contribution=rel.cumsum()/ranks*rel
 return [contribution.sum()/max(1,total),rel[:50].mean(),contribution[:50].sum()/max(1,min(50,total)),total]
# 穷举小并列组的全部排列作为独立判据。
for scores in ([3,2,1],[2,2,1],[1,1,1],[2,2,1,1]):
 for rel in itertools.product([0,1],repeat=len(scores)):
  permitted=[p for p in itertools.permutations(range(len(scores))) if all(scores[p[i]]>=scores[p[i+1]] for i in range(len(scores)-1))]
  expected=np.mean([ordinary([rel[i] for i in order]) for order in permitted],axis=0)
  np.testing.assert_allclose(score_row(np.array(scores),rel),expected,atol=1e-12)
  np.testing.assert_allclose(score_row(np.array(scores)[::-1],rel[::-1]),expected,atol=1e-12)
# 第50位落在并列组中；无相关项；缩小候选库后正例总数改变。
s=np.ones(60);r=np.r_[np.ones(20),np.zeros(40)]
assert abs(score_row(s,r)[1]-1/3)<1e-12
assert score_row(s,np.zeros(60))[0]==0
assert score_row(s[:10],r[:10])[3]==10
q=np.array([[1,1],[1,-1]],np.float32);g=np.array([[1,1],[1,-1],[-1,1]],np.float32)
ql=np.array([[1,1],[1,0]]);gl=np.array([[1,0],[0,1],[0,0]])
a,ar=evaluate_cosine(q,g,ql,gl,[0],[1],device='cpu')
b,br=evaluate_direction_v11(q,g,ql,gl,[0],[1],device='cpu')
for k in ar:np.testing.assert_allclose(ar[k],br[k],atol=1e-12)
assert a['pure_unseen']['map_all'] is None
assert ar['seen'][0,0]!=ar['unseen'][0,0]
c,cr=evaluate_cosine(q,g,ql,gl,[0],[1],device='cpu')
assert a==c
print(json.dumps({'passed':True,'checks':['exhaustive ties','no ties','gallery permutation','boundary50','zero positive','reduced gallery','mixed semantics','empty group','integer evaluator parity','repeatability']}))

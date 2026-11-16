"""冻结CLIP连续对照：原CLIP-RH和CLIP-PCA-ITQ合并成一个阶段1表示。"""
import argparse
import json
from pathlib import Path
import numpy as np
from evaluation.evaluate_features import DATASETS,sha,evaluate_run
from tools.experiments.continuous.run_existing import summarize

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=Path('/home/gmn/datasets/processed'));a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);results=[]
    for dataset in DATASETS:
        source=a.data_root/(dataset+'_zscmr_clip_global_v1');splits=a.data_root/(dataset+'_gzsl_v2')
        report=json.loads((source/'report.json').read_text())
        assert report['status']=='complete' and report['all_feature_arrays_validated']
        assert 'CLIP ViT-B/16' in report['global_features']
        for name in ['image.npy','text.npy','row_indices.npy','labels.npy']:
            assert sha(source/name)==report['output_sha256'][name],name
        for name,expected in report['split_sha256'].items():assert sha(splits/name)==expected,name
        rows=np.load(source/'row_indices.npy')
        assert np.array_equal(np.load(source/'labels.npy'),np.load(splits/'labels_task.npy')[rows])
        provenance={'training':'frozen pretrained CLIP; no task training','feature_report_sha256':sha(source/'report.json'),
                    'feature_report':report,'hash_processing':None}
        for fold in [1,2,3]:
            result=evaluate_run(source,splits,dataset,fold,'CLIP',a.output/f'CLIP_{dataset}_fold{fold}',provenance=provenance)
            results.append(result);summarize(a.output,results,9)
    print('COMPLETE_CLIP',len(results),a.output,flush=True)
if __name__=='__main__':main()

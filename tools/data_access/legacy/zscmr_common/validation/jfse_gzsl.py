"""JFSE 固定三折入口；保留作者损失，CPU TensorFlow 1.15。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
import train as author


def run(args):
    report=json.loads((args.data/'report.json').read_text())
    assert report['status']=='complete'
    image=np.load(args.data/'image.npy',mmap_mode='r')
    text=np.load(args.data/'text.npy',mmap_mode='r')
    labels=np.load(args.data/'labels.npy')
    rows=np.load(args.data/'row_indices.npy')
    fold=np.load(args.data/('fold_%d.npz'%args.fold))
    indices={k:np.searchsorted(rows,fold[k]) for k in ['train','query','gallery']}
    for k,v in indices.items():
        assert np.array_equal(rows[v],fold[k])
    semantics=np.load(args.semantics/'class_semantics.npy')
    assert semantics.shape==(labels.shape[1],512)
    train_rows=indices['train']
    assert not labels[train_rows][:,fold['unseen_columns']].any()
    assert len(train_rows)==5000
    print(json.dumps({'fold':args.fold,'counts':{k:len(v) for k,v in indices.items()},
                      'features':list(image.shape),'labels':list(labels.shape)}),flush=True)
    if args.mode=='check':
        return
    args.output.mkdir(parents=True,exist_ok=False)
    rng=np.random.RandomState(args.seed)
    np.random.seed(args.seed)
    tf.set_random_seed(args.seed)
    # 只在本折训练样本上拟合预处理，查询和检索库不参与拟合。
    sx=MinMaxScaler().fit(image[train_rows])
    st=MinMaxScaler().fit(text[train_rows])
    sample_attrs=labels[train_rows].astype(np.float32).dot(semantics)/labels[train_rows].sum(1,keepdims=True)
    sa=MinMaxScaler().fit(sample_attrs)
    params=author.ModelParams()
    params.visual_feats_dim=params.word_vecs_dim=params.attributes_dim=512
    params.num_classes=labels.shape[1]
    params.batch_size=args.batch_size
    # 作者构造器只有旧数据迭代器依赖；新入口自行加载已核验的固定三折。
    original_iter=author.DataIter
    author.DataIter=lambda batch_size:None
    try:
        model=author.CrossModal(params)
    finally:
        author.DataIter=original_iter
    specs=[('discriminator',model.loss_D,model.dis_img_vars+model.dis_txt_vars,params.lr_d),
           ('generator',model.loss_G,model.gen_img_vars+model.gen_txt_vars,params.lr_g),
           ('regressor',model.loss_Re,model.re_img_vars+model.re_txt_vars,params.lr_r),
           ('domain',model.loss_domain,model.dc_vars,params.lr_r)]
    ops=[tf.train.AdamOptimizer(lr,beta1=0.5).minimize(loss,var_list=variables) for _,loss,variables,lr in specs]
    saver=tf.train.Saver()
    cfg=tf.ConfigProto(device_count={'GPU':0},intra_op_parallelism_threads=2,inter_op_parallelism_threads=2)
    history=[]
    with tf.Session(config=cfg) as sess:
        sess.run(tf.global_variables_initializer())
        epochs=1 if args.mode=='smoke' else args.epochs
        for epoch in range(epochs):
            for start in range(0,len(train_rows),args.batch_size):
                local=np.arange(start,min(start+args.batch_size,len(train_rows)))
                batch=train_rows[local]
                attrs=sa.transform(sample_attrs[local]).astype(np.float32)
                feed={model.feats_train:sx.transform(image[batch]),model.vecs_train:st.transform(text[batch]),
                      model.attributes_train_seen:attrs,model.y:labels[batch].astype(np.int32),
                      model.shape_dann:len(batch),model.l:2./(1.+np.exp(-10.*epoch/max(args.epochs,1)))-1,
                      model.noise_img:rng.normal(size=(len(batch),params.noise_size)),
                      model.noise_txt:rng.normal(size=(len(batch),params.noise_size))}
                for _ in range(5):
                    sess.run(ops[0],feed_dict=feed)
                sess.run(ops[1:],feed_dict=feed)
                losses=sess.run([x[1] for x in specs],feed_dict=feed)
                assert np.isfinite(losses).all()
                history.append({'epoch':epoch,'batch':start,'losses':list(map(float,losses))})
                print(json.dumps(history[-1]),flush=True)
                if args.mode=='smoke':
                    break
        embeddings={}
        for subset in ['query','gallery']:
            chosen=indices[subset]
            if args.mode=='smoke':
                chosen=chosen[:8 if subset=='query' else 64]
            embeddings[subset+'_rows']=rows[chosen]
            for modality,values,scaler,placeholder,embedding in [
                ('image',image,sx,model.feats_train,model.re_ori_img),
                ('text',text,st,model.vecs_train,model.re_ori_txt)]:
                result=[]
                for start in range(0,len(chosen),256):
                    result.append(sess.run(embedding,{placeholder:scaler.transform(values[chosen[start:start+256]])}))
                array=np.concatenate(result)
                assert array.shape==(len(chosen),512) and np.isfinite(array).all()
                embeddings[subset+'_'+modality+'_embeddings']=array
        # 公共后处理基线：同一投影同时用于图、文；不读取查询标签或拟合测试样本。
        projection=np.random.RandomState(args.hash_seed).normal(size=(512,args.bits)).astype(np.float32)
        for subset in ['query','gallery']:
            for modality in ['image','text']:
                key=subset+'_'+modality
                embeddings[key+'_codes']=np.where(embeddings[key+'_embeddings'].dot(projection)>0,1,-1).astype(np.int8)
        np.savez(args.output/'codes.npz',**embeddings)
        np.save(args.output/'hash_projection.npy',projection)
        np.savez(args.output/'scalers.npz',image_scale=sx.scale_,image_min=sx.min_,
                 text_scale=st.scale_,text_min=st.min_,semantic_scale=sa.scale_,semantic_min=sa.min_)
        saver.save(sess,str(args.output/'model'))
    (args.output/'run.json').write_text(json.dumps({'mode':args.mode,'dataset':report['dataset'],'fold':args.fold,
        'seed':args.seed,'bits':args.bits,'hash_seed':args.hash_seed,'epochs':epochs,'steps':len(history),
        'history':history,'device':'CPU','split_sha256':report['split_sha256'],
        'method':'JFSE + shared random-hyperplane hash',
        'label_matching':'author exact-label-vector equality retained',
        'semantics':'mean of active CLIP class-name embeddings',
        'preprocessing':'MinMax fit on fixed 5000 training samples only',
        'scope':'smoke is one real batch, not benchmark result'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--semantics',type=Path,required=True)
    p.add_argument('--fold',type=int,choices=[1,2,3],default=1)
    p.add_argument('--mode',choices=['check','smoke','train'],default='check')
    p.add_argument('--output',type=Path)
    p.add_argument('--epochs',type=int,default=500)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--bits',type=int,default=64)
    p.add_argument('--seed',type=int,default=2024)
    p.add_argument('--hash-seed',type=int,default=2024)
    a=p.parse_args()
    if a.mode!='check' and a.output is None:
        p.error('--output is required for smoke/train')
    run(a)

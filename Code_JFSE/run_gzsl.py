"""JFSE 固定三折入口；第 3.4 节未见类分支，默认物理 GPU 0。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tf_compat import tf, tensorflow
from runtime import session_config, verify_session_device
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
    unseen_columns=fold['unseen_columns'].astype(np.int64)
    assert len(unseen_columns)>0 and len(np.unique(unseen_columns))==len(unseen_columns)
    assert np.all((unseen_columns>=0)&(unseen_columns<labels.shape[1]))
    train_rows=indices['train']
    assert not labels[train_rows][:,fold['unseen_columns']].any()
    assert len(train_rows)==5000
    print(json.dumps({'fold':args.fold,'counts':{k:len(v) for k,v in indices.items()},
                      'features':list(image.shape),'labels':list(labels.shape)}),flush=True)
    if args.mode=='check':
        return
    cfg=session_config(args.device)
    args.output.mkdir(parents=True,exist_ok=False)
    rng=np.random.RandomState(args.seed)
    # 单独随机流使未见批次采样不改变原已见噪声序列。
    unseen_rng=np.random.RandomState(args.seed+1)
    np.random.seed(args.seed)
    tf.set_random_seed(args.seed)
    # 只在本折训练样本上拟合预处理，查询和检索库不参与拟合。
    sx=MinMaxScaler().fit(image[train_rows])
    st=MinMaxScaler().fit(text[train_rows])
    sample_attrs=labels[train_rows].astype(np.float32).dot(semantics)/labels[train_rows].sum(1,keepdims=True)
    sa=MinMaxScaler().fit(sample_attrs)
    unseen_attrs=sa.transform(semantics[unseen_columns]).astype(np.float32)
    unseen_labels=np.eye(labels.shape[1],dtype=np.int32)[unseen_columns]
    params=author.ModelParams()
    params.visual_feats_dim=params.word_vecs_dim=params.attributes_dim=512
    params.num_classes=labels.shape[1]
    params.batch_size=args.batch_size
    params.enable_zero_shot=True
    params.beta_da=args.beta_da
    params.gamma_adv=args.gamma_adv
    params.lambda_cyc=args.lambda_cyc
    # 作者构造器只有旧数据迭代器依赖；新入口自行加载已核验的固定三折。
    original_iter=author.DataIter
    author.DataIter=lambda batch_size:None
    try:
        with tf.device('/GPU:0' if args.device=='gpu:0' else '/CPU:0'):
            model=author.CrossModal(params)
    finally:
        author.DataIter=original_iter
    specs=[('discriminator',model.loss_D,model.dis_img_vars+model.dis_txt_vars,params.lr_d),
           ('generator',model.loss_G,model.gen_img_vars+model.gen_txt_vars,params.lr_g),
           ('regressor',model.loss_Re,model.re_img_vars+model.re_txt_vars,params.lr_r),
           ('domain',model.loss_domain,model.dc_vars,params.lr_r)]
    with tf.device('/GPU:0' if args.device=='gpu:0' else '/CPU:0'):
        ops=[tf.train.AdamOptimizer(lr,beta1=0.5).minimize(loss,var_list=variables) for _,loss,variables,lr in specs]
    component_names=['da_seen','da_unseen','da_zero','adv_seen','adv_unseen','adv_zero',
                     'cyc_seen','cyc_unseen','cyc_zero']
    component_tensors=[getattr(model,'loss_'+name) for name in component_names]
    saver=tf.train.Saver()
    history=[]
    with tf.Session(config=cfg) as sess:
        device_info=verify_session_device(sess,args.device)
        print(json.dumps({'device':device_info}),flush=True)
        sess.run(tf.global_variables_initializer())
        epochs=1 if args.mode=='smoke' else args.epochs
        for epoch in range(epochs):
            for start in range(0,len(train_rows),args.batch_size):
                local=np.arange(start,min(start+args.batch_size,len(train_rows)))
                batch=train_rows[local]
                attrs=sa.transform(sample_attrs[local]).astype(np.float32)
                # 只采样本折未见类别名称；不读取任何未见真实样本。
                unseen_count=args.unseen_batch_size or len(batch)
                selected=unseen_rng.randint(len(unseen_columns),size=unseen_count)
                feed={model.feats_train:sx.transform(image[batch]),model.vecs_train:st.transform(text[batch]),
                      model.attributes_train_seen:attrs,model.y:labels[batch].astype(np.int32),
                      model.shape_dann:len(batch),model.l:2./(1.+np.exp(-10.*epoch/max(args.epochs,1)))-1,
                      model.noise_img:rng.normal(size=(len(batch),params.noise_size)),
                      model.noise_txt:rng.normal(size=(len(batch),params.noise_size)),
                      model.attributes_train_unseen:unseen_attrs[selected],
                      model.y_unseen:unseen_labels[selected],
                      model.noise_img_unseen:unseen_rng.normal(size=(unseen_count,params.noise_size)),
                      model.noise_txt_unseen:unseen_rng.normal(size=(unseen_count,params.noise_size))}
                for _ in range(5):
                    sess.run(ops[0],feed_dict=feed)
                # 明确按 Algorithm 1 的 G、R、M 顺序更新，避免同次 fetch 的更新顺序不定。
                for op in ops[1:]:
                    sess.run(op,feed_dict=feed)
                losses,components=sess.run([[x[1] for x in specs],component_tensors],feed_dict=feed)
                assert np.isfinite(losses).all() and np.isfinite(components).all()
                sampled_classes,class_counts=np.unique(unseen_columns[selected],return_counts=True)
                history.append({'epoch':epoch,'batch':start,'losses':list(map(float,losses)),
                                'components':dict(zip(component_names,map(float,components))),
                                'unseen_class_counts':dict(zip(sampled_classes.tolist(),class_counts.tolist()))})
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
        'history':history,'device':args.device,'device_info':device_info,
        'tensorflow_version':tensorflow.__version__,'split_sha256':report['split_sha256'],
        'objective':'JFSE section 3.4 equations 17-19; CMPM; shared beta/gamma/lambda',
        'loss_order':[x[0] for x in specs],
        'loss_weights':{'beta_da':args.beta_da,'gamma_adv':args.gamma_adv,'lambda_cyc':args.lambda_cyc},
        'unseen_columns':unseen_columns.tolist(),'unseen_seed':args.seed+1,
        'unseen_batch_size':args.unseen_batch_size or 'match actual seen batch',
        'unseen_sampling':'uniform classes with replacement; independent image/text Gaussian noise',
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
    p.add_argument('--device',choices=['gpu:0','cpu'],default='gpu:0')
    p.add_argument('--mode',choices=['check','smoke','train'],default='check')
    p.add_argument('--output',type=Path)
    p.add_argument('--epochs',type=int,default=500)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--unseen-batch-size',type=int,default=0,
                   help='0: match actual seen batch; positive: fixed synthetic unseen batch size')
    p.add_argument('--beta-da',type=float,default=0.0001)
    p.add_argument('--gamma-adv',type=float,default=0.01)
    p.add_argument('--lambda-cyc',type=float,default=0.1)
    p.add_argument('--bits',type=int,default=64)
    p.add_argument('--seed',type=int,default=2024)
    p.add_argument('--hash-seed',type=int,default=2024)
    a=p.parse_args()
    if a.batch_size<=0 or a.epochs<=0 or a.bits<=0 or a.unseen_batch_size<0:
        p.error('batch-size, epochs, bits must be positive; unseen-batch-size must be nonnegative')
    if not all(np.isfinite(v) and v>0 for v in [a.beta_da,a.gamma_adv,a.lambda_cyc]):
        p.error('beta-da, gamma-adv and lambda-cyc must be finite and positive')
    if a.mode!='check' and a.output is None:
        p.error('--output is required for smoke/train')
    run(a)

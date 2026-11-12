import torch
import torch.nn.functional as F
import tqdm

def compress_cuda(database_loader, query_loader, model_I, model_T):
    re_BI = list([])
    re_BT = list([])
    re_L = list([])
    with torch.no_grad():
        for idx, (data_I, data_T, feat_I, feat_T, label, _) in enumerate(database_loader):
            var_data_I = data_I.cuda()
            code_I = model_I(var_data_I)
            code_I = torch.sign(code_I)
            re_BI.extend(code_I)
            
            var_data_T = data_T.cuda()
            code_T = model_T(var_data_T)
            code_T = torch.sign(code_T)
            re_BT.extend(code_T)

            re_L.extend(label.cuda())

        qu_BI = list([])
        qu_BT = list([])
        qu_L = list([])
        for _, (data_I, data_T, feat_I, feat_T, label, _) in enumerate(query_loader):
            var_data_I = data_I.cuda()
            code_I = model_I(var_data_I)
            code_I = torch.sign(code_I)
            qu_BI.extend(code_I)
            
            var_data_T = data_T.cuda()
            code_T = model_T(var_data_T)
            code_T = torch.sign(code_T)
            qu_BT.extend(code_T)

            qu_L.extend(label.cuda())

    re_BI = torch.stack(re_BI)
    re_BT = torch.stack(re_BT)
    re_L = torch.stack(re_L)

    qu_BI = torch.stack(qu_BI)
    qu_BT = torch.stack(qu_BT)
    qu_L = torch.stack(qu_L)
    
    return re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L


def compress_ca_cuda(database_loader, query_loader, template, model_I, model_T):
    re_BI = list([])
    re_BT = list([])
    re_L = list([])
    with torch.no_grad():
        for idx, (data_I, data_T, feat_I, feat_T, bow_T, label, _) in enumerate(tqdm.tqdm(database_loader)):
            
            bow_T = bow_T.cuda()
            var_data_I = data_I.cuda()   
            feat_I = feat_I.cuda()
            code_I, _ = model_I(var_data_I, feat_I, bow_T)
            code_I = torch.sign(code_I)
            re_BI.extend(code_I)
            
            var_data_T = data_T.cuda()
            feat_T = feat_T.cuda()
            code_T, _ = model_T(var_data_T, feat_T, bow_T)
            # code_T = model_T(bow_T)
            code_T = torch.sign(code_T)
            re_BT.extend(code_T)

            re_L.extend(label.cuda())

        qu_BI = list([])
        qu_BT = list([])
        qu_L = list([])
        for _, (data_I, data_T, feat_I, feat_T, bow_T, label, _) in enumerate(tqdm.tqdm(query_loader)):
            
            bow_T = bow_T.cuda()
            var_data_I = data_I.cuda()
            feat_I = feat_I.cuda()
            code_I, _ = model_I(var_data_I, feat_I, bow_T)
            code_I = torch.sign(code_I)
            qu_BI.extend(code_I)
            
            var_data_T = data_T.cuda()
            feat_T = feat_T.cuda()
            code_T, _ = model_T(var_data_T, feat_T, bow_T)
            # code_T = model_T(bow_T)
            code_T = torch.sign(code_T)
            qu_BT.extend(code_T)

            qu_L.extend(label.cuda())

    re_BI = torch.stack(re_BI)
    re_BT = torch.stack(re_BT)
    re_L = torch.stack(re_L)

    qu_BI = torch.stack(qu_BI)
    qu_BT = torch.stack(qu_BT)
    qu_L = torch.stack(qu_L)
    
    return re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L

def compress_generalization_cuda(database_loader, query_loader, model_I, model_T):
    re_BI = list([])
    re_BT = list([])
    re_L = list([])
    with torch.no_grad():
        # for idx, (data_I, data_T, feat_I, feat_T, label, _) in enumerate(tqdm.tqdm(database_loader)):
        for idx, (data_I, data_T, feat_I, feat_T, label, _) in enumerate(database_loader):
            
            var_data_I = data_I.cuda()   
            feat_I = feat_I.cuda()
            code_I, _ = model_I(var_data_I, feat_I)
            code_I = torch.sign(code_I)
            re_BI.extend(code_I)
            
            var_data_T = data_T.cuda()
            feat_T = feat_T.cuda()
            code_T, _ = model_T(var_data_T, feat_T)
            # code_T = model_T(bow_T)
            code_T = torch.sign(code_T)
            re_BT.extend(code_T)

            re_L.extend(label.cuda())

        qu_BI = list([])
        qu_BT = list([])
        qu_L = list([])
        for _, (data_I, data_T, feat_I, feat_T, label, _) in enumerate(query_loader):
            
            var_data_I = data_I.cuda()
            feat_I = feat_I.cuda()
            code_I, _ = model_I(var_data_I, feat_I)
            code_I = torch.sign(code_I)
            qu_BI.extend(code_I)
            
            var_data_T = data_T.cuda()
            feat_T = feat_T.cuda()
            code_T, _ = model_T(var_data_T, feat_T)
            # code_T = model_T(bow_T)
            code_T = torch.sign(code_T)
            qu_BT.extend(code_T)

            qu_L.extend(label.cuda())

    re_BI = torch.stack(re_BI)
    re_BT = torch.stack(re_BT)
    re_L = torch.stack(re_L)

    qu_BI = torch.stack(qu_BI)
    qu_BT = torch.stack(qu_BT)
    qu_L = torch.stack(qu_L)
    
    return re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L

def compress_generalization_trans_cuda(database_loader, query_loader, model_I, model_T):
    re_BI = list([])
    re_BT = list([])
    re_L = list([])
    with torch.no_grad():
        # for idx, (data_I, data_T, feat_I, feat_T, label, _) in enumerate(tqdm.tqdm(database_loader)):
        for idx, (data_I, data_T, feat_I, feat_T, label, _) in enumerate(database_loader):
            
            var_data_I = data_I.cuda()   
            feat_I = feat_I.cuda()
            code_I, _, _, _ = model_I(var_data_I, feat_I)
            code_I = torch.sign(code_I)
            re_BI.extend(code_I)
            
            var_data_T = data_T.cuda()
            feat_T = feat_T.cuda()
            code_T, _, _, _ = model_T(var_data_T, feat_T)
            # code_T = model_T(bow_T)
            code_T = torch.sign(code_T)
            re_BT.extend(code_T)

            re_L.extend(label.cuda())

        qu_BI = list([])
        qu_BT = list([])
        qu_L = list([])
        for _, (data_I, data_T, feat_I, feat_T, label, _) in enumerate(query_loader):
            
            var_data_I = data_I.cuda()
            feat_I = feat_I.cuda()
            code_I, _, _, _ = model_I(var_data_I, feat_I)
            code_I = torch.sign(code_I)
            qu_BI.extend(code_I)
            
            var_data_T = data_T.cuda()
            feat_T = feat_T.cuda()
            code_T, _, _, _ = model_T(var_data_T, feat_T)
            # code_T = model_T(bow_T)
            code_T = torch.sign(code_T)
            qu_BT.extend(code_T)

            qu_L.extend(label.cuda())

    re_BI = torch.stack(re_BI)
    re_BT = torch.stack(re_BT)
    re_L = torch.stack(re_L)

    qu_BI = torch.stack(qu_BI)
    qu_BT = torch.stack(qu_BT)
    qu_L = torch.stack(qu_L)
    
    return re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L

# def compress_ca_s_cuda(database_loader, query_loader, template, model_I, model_T):
#     re_BI = list([])
#     re_BT = list([])
#     re_L = list([])
#     with torch.no_grad():
#         for idx, (data_I, data_T, feat_I, feat_T, bow_T, label, _) in enumerate(database_loader):
#             feat_T = feat_T.cuda()
#             bow_T = bow_T.cuda()
#             var_data_I = data_I.cuda()   
#             code_I, _ = model_I(var_data_I, bow_T)
#             code_I = torch.sign(code_I)
#             re_BI.extend(code_I)
            
#             # var_data_T = data_T.cuda()
#             code_T = model_T(feat_T)
#             # code_T = model_T(bow_T)
#             code_T = torch.sign(code_T)
#             re_BT.extend(code_T)

#             re_L.extend(label.cuda())

#         qu_BI = list([])
#         qu_BT = list([])
#         qu_L = list([])
#         for _, (data_I, data_T, feat_I, feat_T, bow_T, label, _) in enumerate(query_loader):
#             feat_T = feat_T.cuda()
#             bow_T = bow_T.cuda()
#             var_data_I = data_I.cuda()
#             code_I, _ = model_I(var_data_I, bow_T)
#             code_I = torch.sign(code_I)
#             qu_BI.extend(code_I)
            
#             var_data_T = data_T.cuda()
#             code_T = model_T(feat_T)
#             # code_T = model_T(bow_T)
#             code_T = torch.sign(code_T)
#             qu_BT.extend(code_T)

#             qu_L.extend(label.cuda())

#     re_BI = torch.stack(re_BI)
#     re_BT = torch.stack(re_BT)
#     re_L = torch.stack(re_L)

#     qu_BI = torch.stack(qu_BI)
#     qu_BT = torch.stack(qu_BT)
#     qu_L = torch.stack(qu_L)
    
#     return re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L


def compress_feat_cuda(database_loader, query_loader, model_I, model_T):
    re_BI = list([])
    re_BT = list([])
    re_L = list([])
    with torch.no_grad():
        for idx, (data_I, data_T, feat_I, feat_T, label, _) in enumerate(database_loader):
            var_data_I = feat_I.cuda()
            code_I = model_I(var_data_I)
            code_I = torch.sign(code_I)
            re_BI.extend(code_I)
            
            var_data_T = feat_T.cuda()
            code_T = model_T(var_data_T)
            code_T = torch.sign(code_T)
            re_BT.extend(code_T)

            re_L.extend(label.cuda())

        qu_BI = list([])
        qu_BT = list([])
        qu_L = list([])
        for _, (data_I, data_T, feat_I, feat_T, label, _) in enumerate(query_loader):
            var_data_I = feat_I.cuda()
            code_I = model_I(var_data_I)
            code_I = torch.sign(code_I)
            qu_BI.extend(code_I)
            
            var_data_T = feat_T.cuda()
            code_T = model_T(var_data_T)
            code_T = torch.sign(code_T)
            qu_BT.extend(code_T)

            qu_L.extend(label.cuda())

    re_BI = torch.stack(re_BI)
    re_BT = torch.stack(re_BT)
    re_L = torch.stack(re_L)

    qu_BI = torch.stack(qu_BI)
    qu_BT = torch.stack(qu_BT)
    qu_L = torch.stack(qu_L)
    
    return re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L

def compress_dataloader_cuda(data_loader, model_I, model_T):
    data_BI = list([])
    data_BT = list([])
    data_L = list([])
    with torch.no_grad():
        for idx, (data_I, data_T, label, _) in enumerate(data_loader):
            var_data_I = data_I.cuda()
            code_I = model_I(var_data_I)
            code_I = torch.sign(code_I)
            data_BI.extend(code_I)
            
            var_data_T = data_T.cuda()
            code_T = model_T(var_data_T)
            code_T = torch.sign(code_T)
            data_BT.extend(code_T)

            data_L.extend(label.cuda())

    data_BI = torch.stack(data_BI)
    data_BT = torch.stack(data_BT)
    data_L = torch.stack(data_L)
    
    return data_BI, data_BT, data_L

def calc_cosine_dist(F1, F2):
    """
    :param B1:  vector [n]
    :param B2:  vector [r*n]
    :return: hamming distance [r]
    """
    if len(F1.shape) < 2:
        F1 = F1.unsqueeze(0)
    distH = F.cosine_similarity(F1.unsqueeze(1), F2.unsqueeze(0), dim=2)
    # distH = F.cosine_similarity(F1, F2, dim=1)
    return distH


def calc_hamming_dist(B1, B2):
    q = B2.shape[1]
    if len(B1.shape) < 2:
        B1 = B1.unsqueeze(0)
    distH = 0.5 * (q - B1.mm(B2.t()))
    return distH

# origin
def calculate_top_map_cuda(qu_B, re_B, qu_L, re_L, topk=None):
    # qB: {-1,+1}^{mxq}
    # rB: {-1,+1}^{nxq}
    # query_L: {0,1}^{mxl}
    # retrieval_L: {0,1}^{nxl}

    num_query = qu_L.shape[0]

    map = 0
    if topk is None:
        topk = re_L.shape[0]
    for iter in range(num_query):
        q_L = qu_L[iter]
        if len(q_L.shape) < 2:
            q_L = q_L.unsqueeze(0)
        gnd = (q_L.mm(re_L.transpose(0, 1)) > 0).squeeze().type(torch.float32)
        
        hamm = calc_hamming_dist(qu_B[iter, :], re_B)
        _, ind = torch.sort(hamm, stable=True)  # 默认稳定排序
        ind.squeeze_()
        gnd = gnd[ind]
        tgnd = gnd[:topk]
        tsum = torch.sum(tgnd)
        if tsum == 0:
            continue

        count = torch.arange(1, int(tsum) + 1).type(torch.float32)
        tindex = torch.nonzero(tgnd).squeeze().type(torch.float32) + 1.0
        if tindex.is_cuda:
            count = count.cuda()
        map = map + torch.mean(count / tindex)
    map = map / num_query
    return map

def calculate_top_smap_cuda(qu_B, re_B, qu_L, re_L, topk=None):
    # qB: {-1,+1}^{mxq}
    # rB: {-1,+1}^{nxq}
    # query_L: {0,1}^{mxl}
    # retrieval_L: {0,1}^{nxl}

    num_query = qu_L.shape[0]

    map = 0
    if topk is None:
        topk = re_L.shape[0]
    for iter in range(num_query):
        q_L = qu_L[iter]
        if len(q_L.shape) < 2:
            q_L = q_L.unsqueeze(0)
        # gnd = (q_L.mm(re_L.transpose(0, 1)) > 0).squeeze().type(torch.float32)
        gnd = (q_L == re_L).all(dim=1).type(torch.float32)
        hamm = calc_hamming_dist(qu_B[iter, :], re_B)
        _, ind = torch.sort(hamm, stable=True)  # 默认稳定排序
        ind.squeeze_()
        gnd = gnd[ind]
        tgnd = gnd[:topk]
        tsum = torch.sum(tgnd)
        if tsum == 0:
            continue

        count = torch.arange(1, int(tsum) + 1).type(torch.float32)
        tindex = torch.nonzero(tgnd).squeeze().type(torch.float32) + 1.0
        if tindex.is_cuda:
            count = count.cuda()
        map = map + torch.mean(count / tindex)
    map = map / num_query
    return map

def calculate_top_recall(qu_B, re_B, qu_L, re_L, topk=2):
    """
    :param qu_B: {-1,+1}^{mxq} query bits
    :param re_B: {-1,+1}^{nxq} retrieval bits
    :param qu_L: {0,1}^{mxl} query label
    :param re_L: {0,1}^{nxl} retrieval label
    :param topk: 根据汉明距离
    :return:
    """
    num_query = qu_L.shape[0]
    map = 0.
    if topk is None:
        topk = re_L.shape[1]
        
    recalls = []
    for iter in range(num_query):
        q_L = qu_L[iter]
        if len(q_L.shape) < 2:
            q_L = q_L.unsqueeze(0)
        gnd = (q_L.mm(re_L.transpose(0, 1)) > 0).squeeze().type(torch.float32)
        # gnd = (q_L == re_L).all(dim=1).type(torch.float32)
        hamm = calc_hamming_dist(qu_B[iter, :], re_B).squeeze()
        
         # 筛选汉明距离小于等于 k 的样本
        relevant_indices = (hamm <= topk).nonzero(as_tuple=True)[0] # 满足条件的索引
        
        # 计算检索出的相关样本数量
        retrieved_relevant = (re_L[relevant_indices] == q_L).all(dim=1).sum()
        
        # 计算数据库中所有相关样本数量
        total_relevant = (re_L == q_L).all(dim=1).sum()
        
        # 避免除以 0 的问题
        if total_relevant > 0:
            recall = retrieved_relevant / total_relevant
        else:
            recall = 0.0
            
        recalls.append(recall)
    
    # recall = torch.mean(recalls)
    mean_recall = sum(recalls) / len(recalls)
    
    return mean_recall


def calculate_top_map_cosine_cuda(qu_B, re_B, qu_L, re_L, topk):
    """
    :param qu_B: {-1,+1}^{mxq} query bits
    :param re_B: {-1,+1}^{nxq} retrieval bits
    :param qu_L: {0,1}^{mxl} query label
    :param re_L: {0,1}^{nxl} retrieval label
    :param topk:
    :return:
    """
    num_query = qu_L.shape[0]
    map = 0.
    if topk is None:
        topk = re_L.shape[0]

    for iter in range(num_query):
        q_L = qu_L[iter]
        if len(q_L.shape) < 2:
            q_L = q_L.unsqueeze(0)
        gnd = (q_L.mm(re_L.transpose(0, 1)) > 0).squeeze().type(torch.float32)
        cos_sim = calc_cosine_dist(qu_B[iter, :], re_B) # 计算余弦相似度
        _, ind = torch.sort(cos_sim, stable=True, descending=True)  # 默认稳定排序
        ind.squeeze_()
        gnd = gnd[ind]
        tgnd = gnd[:topk]
        tsum = torch.sum(tgnd)
        if tsum == 0:
            continue

        count = torch.arange(1, int(tsum) + 1).cuda().type(torch.float32)
        tindex = torch.nonzero(tgnd).squeeze().type(torch.float32) + 1.0
        map = map + torch.mean(count / tindex)
    
    map = map / num_query
    return map
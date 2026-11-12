import os.path as osp
import os
import datetime

import tqdm
import numpy as np

import torch.utils.data as data
import torch
import torch.nn.functional as F

from trainer.base_trainer_generalization_folder import BaseTrainer
# from models.model_head_select import ImgNet, TxtNet
# from models.model_head_select import ImgNet_s, TxtNet_s, ImgNet, TxtNet
from models.model_head_select_g import ImgNet, TxtNet

# from sklearn.cluster import KMeans, estimate_bandwidth
from sklearn.cluster import estimate_bandwidth
from meanshift.mean_shift_cosine_gpu import MeanShiftCosine
from transformers import set_seed
import math
import pickle
from torch_kmeans import KMeans


class Trainer(BaseTrainer):
    def __init__(self, args) -> None:
        super().__init__(args)

    def load_train_data(self, file_paths):
        
        image_attn_list = []
        image_feat_list = []
        text_attn_list = []
        text_feat_list = []

        for file_path in tqdm.tqdm(file_paths):
            data = np.load(file_path, allow_pickle=True).item()
            image_attn_list.append(data['image_attn'])
            image_feat_list.append(data['image_feat'])
            text_attn_list.append(data['text_attn'])
            text_feat_list.append(data['text_feat'])
            
        image_attn = np.concatenate(image_attn_list, axis=0).reshape(len(image_attn_list),-1,512)
        image_feat = np.concatenate(image_feat_list, axis=0)
        text_attn = np.concatenate(text_attn_list, axis=0).reshape(len(text_attn_list),-1,512)
        text_feat = np.concatenate(text_feat_list, axis=0)
            
        return image_attn, text_attn, image_feat, text_feat
    
    def mixup_data(self, x_I, x_T, x_I_feat, x_T_feat, alpha=1.0, use_cuda=True):
        '''Returns mixed inputs, pairs of targets, and lambda'''
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1

        batch_size = x_I.size()[0]
        if use_cuda:
            index = torch.randperm(batch_size).to(x_I.device)
        else:
            index = torch.randperm(batch_size)

        mixed_x_I = lam * x_I + (1 - lam) * x_I[index, :]
        mixed_x_T = lam * x_T + (1 - lam) * x_T[index, :]
        mixed_x_I_feat = lam * x_I_feat + (1 - lam) * x_I_feat[index, :]
        mixed_x_T_feat = lam * x_T_feat + (1 - lam) * x_T_feat[index, :]
        return mixed_x_I, mixed_x_T, mixed_x_I_feat, mixed_x_T_feat, lam
    
    def train(self):        
        
        reuslt_source = np.zeros((len(self.dataloader_split), 4))
        reuslt_target = np.zeros((len(self.dataloader_split), 4))
    
        for folder, folder_dataloader in self.dataloader_split.items():
            self.train_dataloader_source = folder_dataloader['source_train']
            self.test_dataloader_source = folder_dataloader['source_test']
            self.database_dataloader_source = folder_dataloader['source_database']
            self.test_dataloader_target = folder_dataloader['target_test']
            self.database_dataloader_target = folder_dataloader['target_database']
            
            self.I_tr_source, self.T_tr_source, _, _ = self.load_train_data(self.train_dataloader_source.dataset.files)
            
            # 加载模型
            self.ImgNet = ImgNet(args=self.args).cuda()
            self.TxtNet = TxtNet(args=self.args).cuda()
            
            if self.args.HARD_MASK == 'True':
                self.ImgNet.hard_mask= self.load_image_init_mask().to(torch.float32).cuda()
                self.TxtNet.hard_mask = self.load_text_init_mask().to(torch.float32).cuda()
                self.ImgNet.update_mask()
                self.TxtNet.update_mask()
            
            del self.I_tr_source
            del self.T_tr_source
            
            self.opt_I = torch.optim.Adam(self.ImgNet.parameters(), lr=self.args.LR, weight_decay=self.args.WD)
            self.opt_T = torch.optim.Adam(self.TxtNet.parameters(), lr=self.args.LR, weight_decay=self.args.WD)
            best = 0
            for epoch in tqdm.tqdm(np.arange(self.args.EPOCHS_SELECT)):
                self.ImgNet.set_alpha(epoch)
                self.TxtNet.set_alpha(epoch)
                
                for idx, (img_attn, txt_attn, img_feat, txt_feat, label, index) in enumerate(self.train_dataloader_source):
                    
                    img_attn = img_attn.cuda()
                    txt_attn = txt_attn.cuda()
                    
                    img_feat = img_feat.cuda()
                    txt_feat = txt_feat.cuda()
                    
                    img_attn_mixup, txt_attn_mixup, img_feat_mixup, txt_feat_mixup, _ = self.mixup_data(img_attn, txt_attn, img_feat, txt_feat)   
                    
                    img_code_token, img_code_feat, img_code_token_mask, img_code_feat_mask = self.ImgNet(img_attn, img_feat, img_attn_mixup)
                    txt_code_token, txt_code_feat, txt_code_token_mask, txt_code_feat_mask = self.TxtNet(txt_attn, txt_feat, txt_attn_mixup)
                    
                    imgmask_loss = sum([torch.sum(torch.abs(param)) for param in self.ImgNet.mask.parameters()])
                    txtmask_loss = sum([torch.sum(torch.abs(param)) for param in self.TxtNet.mask.parameters()])
                    
                    l1_mask_loss = imgmask_loss + txtmask_loss

                    img_entropy_loss = 0
                    txt_entropy_loss = 0
                    for param in self.ImgNet.mask.parameters():
                        if param.requires_grad:
                            prob = F.softmax(param.view(-1), dim=0)  # 将参数展平并归一化为概率分布
                            img_entropy_loss += -torch.sum(prob * torch.log(prob + 1e-10))  # 计算熵并累加
                    for param in self.TxtNet.mask.parameters():
                        if param.requires_grad:
                            prob = F.softmax(param.view(-1), dim=0)  # 将参数展平并归一化为概率分布
                            txt_entropy_loss += -torch.sum(prob * torch.log(prob + 1e-10))  # 计算熵并累加
                    
                    img_global_entropy_loss = 0
                    txt_global_entropy_loss = 0   
                    for param in self.ImgNet.mask_global.parameters():
                        if param.requires_grad:
                            prob = F.softmax(param.view(-1), dim=0)  # 将参数展平并归一化为概率分布
                            img_global_entropy_loss += -torch.sum(prob * torch.log(prob + 1e-10))  # 计算熵并累加
                    for param in self.TxtNet.mask_global.parameters():
                        if param.requires_grad:
                            prob = F.softmax(param.view(-1), dim=0)  # 将参数展平并归一化为概率分布
                            txt_global_entropy_loss += -torch.sum(prob * torch.log(prob + 1e-10))  # 计算熵并累加
                    
                    entropy_loss = img_entropy_loss + txt_entropy_loss
                    entropy_global_loss = img_global_entropy_loss + txt_global_entropy_loss
                    
                    contrastive_loss_token = self.contrastiveLoss(img_code_token, txt_code_token, temperature=self.args.TEMPERATURE)
                    contrastive_loss_feat = self.contrastiveLoss(img_code_feat, txt_code_feat, temperature=self.args.TEMPERATURE)
                    
                    contrastive_loss = contrastive_loss_token 
                    contrastive_loss_f = contrastive_loss_feat
                    
                    img_feat = torch.cat([img_feat, img_feat_mixup], dim=0)
                    txt_feat = torch.cat([txt_feat, txt_feat_mixup], dim=0)
                    
                    restore_loss = F.mse_loss(img_code_feat, img_feat) + F.mse_loss(txt_code_feat, txt_feat)
                    restore_loss_2 = F.mse_loss(img_code_feat, txt_feat) + F.mse_loss(txt_code_feat, img_feat)
                    
                    loss = 1*contrastive_loss + self.args.lambda1*contrastive_loss_f + self.args.lambda2*restore_loss + self.args.lambda3*restore_loss_2 + self.args.a1*entropy_loss 
                    
                    self.opt_I.zero_grad()
                    self.opt_T.zero_grad()
                    loss.backward()
                    self.opt_I.step()
                    self.opt_T.step()
                    
                if (epoch+1) % self.args.EVAL_INTERVAL == 0 or (epoch+1)==1:
                    self.ImgNet.mask.mask.data = self.sparse_softmax(self.ImgNet.mask.mask.data)
                    self.TxtNet.mask.mask.data = self.sparse_softmax(self.TxtNet.mask.mask.data)
            
                if (epoch+1) % self.args.EVAL_INTERVAL == 0:
                    print('Epoch: {}, Loss: {} Loss_contrastive: {} Loss_restore_1: {} Loss_restore_2: {}'.format(epoch+1, loss, contrastive_loss, restore_loss, restore_loss_2))
                    i2t_source, t2i_source, i2i_source, t2t_source, i2t_target, t2i_target, i2i_target, t2t_target = self.performance_eval_generalization_trans(topk=50)
        
                    save_path = osp.join(self.args.RESULT_SAVE_PATH)

                    save_file = osp.join(save_path,  f'{self.args.DATASET_NAME}_{self.args.CODE_LEN}bit_genralization_v8_hmt{self.args.hard_mask_threshold}_mp{self.args.MASK_PROB}.txt')
                    save_file_total = osp.join(save_path, 'Total',  f'{self.args.DATASET_NAME}_{self.args.CODE_LEN}bit_genralization_v8_hmt{self.args.hard_mask_threshold}_mp{self.args.MASK_PROB}.txt')
                    
                    os.makedirs(os.path.dirname(save_file), exist_ok=True)
                    os.makedirs(os.path.dirname(save_file_total), exist_ok=True)
                    now = datetime.datetime.now()
                    
                    with open(save_file_total, 'a+') as f:
                        f.write('[%s %s-%d-%d-source] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f \n' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, epoch, i2t_source, t2i_source, i2i_source, t2t_source))
                        f.write('[%s %s-%d-%d-target] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f \n' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, epoch, i2t_target, t2i_target, i2i_target, t2t_target))
                    
                    avg = (i2t_source + t2i_source) / 2.
                    print(f'avg {avg} best {best}')
                    
                    if avg > best:
                        
                        reuslt_source[folder][0] = i2t_source
                        reuslt_source[folder][1] = t2i_source
                        reuslt_source[folder][2] = i2i_source
                        reuslt_source[folder][3] = t2t_source
                        
                        reuslt_target[folder][0] = i2t_target
                        reuslt_target[folder][1] = t2i_target
                        reuslt_target[folder][2] = i2t_target
                        reuslt_target[folder][3] = t2i_target
                        
                        with open(save_file, 'a+') as f:
                            f.write('[%s %s-%d-%d-source] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f \n' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, epoch, i2t_source, t2i_source, i2i_source, t2t_source))
                            f.write('[%s %s-%d-%d-target] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f \n' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, epoch, i2t_target, t2i_target, i2i_target, t2t_target))
                        
                        print('[%s %s-%d-%d-source] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, epoch, i2t_source, t2i_source, i2i_source, t2t_source))        
                        print('[%s %s-%d-%d-target] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, epoch, i2t_target, t2i_target, i2i_target, t2t_target))  
                        best = avg
                    
                    self.ImgNet.train()
                    self.TxtNet.train()
            
            with open(save_file, 'a+') as f:
                f.write('\n')
            with open(save_file_total, 'a+') as f:
                f.write('\n')
                
        reuslt_source_mean = np.mean(reuslt_source, axis=0)
        reuslt_target_mean = np.mean(reuslt_target, axis=0)
        
        with open(save_file, 'a+') as f:
            f.write('---------------------------------------------------mean-------------------------------------------------------- \n')
            f.write('[%s %s-%d-%d-source] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f \n' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, epoch, reuslt_source_mean[0], reuslt_source_mean[1], reuslt_source_mean[2], reuslt_source_mean[3]))
            f.write('[%s %s-%d-%d-target] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f \n' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, epoch, reuslt_target_mean[0], reuslt_target_mean[1], reuslt_target_mean[2], reuslt_target_mean[3]))
            f.write('--------------------------------------------------------------------------------------------------------------- \n')


        with open(save_file_total, 'a+') as f:
            f.write('---------------------------------------------------mean-------------------------------------------------------- \n')
            f.write('[%s %s-%d-%d-source] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f \n' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, epoch, reuslt_source_mean[0], reuslt_source_mean[1], reuslt_source_mean[2], reuslt_source_mean[3]))
            f.write('[%s %s-%d-%d-target] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f \n' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, epoch, reuslt_target_mean[0], reuslt_target_mean[1], reuslt_target_mean[2], reuslt_target_mean[3]))
            f.write('--------------------------------------------------------------------------------------------------------------- \n')
            
        print('----------------------------------------mean-------------------------------------------------')
        print('[%s %s-%d-%d-source] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, epoch, reuslt_source_mean[0], reuslt_source_mean[1], reuslt_source_mean[2], reuslt_source_mean[3]))        
        print('[%s %s-%d-%d-target] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, epoch, reuslt_target_mean[0], reuslt_target_mean[1], reuslt_target_mean[2], reuslt_target_mean[3]))  
        print('---------------------------------------------------------------------------------------------')

    def compute_inter_cluster_divergence_gpu(self, cluster_centers):
        # 确保 cluster_centers 在 GPU 上
        # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # cluster_centers = cluster_centers.to(device)
        
        cluster_centers = cluster_centers.cuda()

        n_clusters = cluster_centers.shape[0]
        divergence_sum = 0.0
        count = 0

        # 两两计算距离
        for i in range(n_clusters):
            for j in range(i + 1, n_clusters):
                # 计算欧几里得距离
                distance = torch.norm(cluster_centers[i] - cluster_centers[j])
                divergence_sum += distance
                count += 1

        # 返回平均类间距离
        return divergence_sum / count if count > 0 else 0
    
    
    def load_image_init_mask(self,):
        set_seed(2024)
        # 使用 KMeans 聚类
        num_clusters = 2  # 设置聚类的类别数
        # kmeans = KMeans(n_clusters=num_clusters, random_state=42)
        if self.args.DATASET_NAME == 'NUSWIDE':    
            kmeans = KMeans(n_clusters=7, seed=42, verbose=False)
            
        if self.args.DATASET_NAME == 'MSCOCO':
            kmeans = KMeans(n_clusters=27, seed=42, verbose=False)
        if self.args.DATASET_NAME == 'MIRFlickr':
            kmeans = KMeans(n_clusters=8, seed=42, verbose=False)
        # # mean_shift = MeanShiftCosine(bandwidth=0.05, cluster_all=True, GPU=True)

        num_heads = 12
        num_layers = 12

        # 初始化用于存储散度的列表
        intra_cluster_divergences = []
        inter_cluster_divergences = []
        global_cluster_divergences = []
        
        train_num = self.I_tr_source.shape[0]
        # 生成从 1 到 train_num 的列表并打乱
        indices_total = np.arange(0, train_num)  # 生成从 1 到 train_num 的数组
        np.random.shuffle(indices_total)  # 对数组进行随机打乱
        indices = []
        
        # 随机选择 train_num 个样本
        chunk_num = math.ceil(train_num / 5)
        for i in range(5):            
            indices.append(indices_total[i * chunk_num:(i+1) * chunk_num])   
        
        # 循环每个样本
        dis_head_layer_indices = []
        for indices_per in tqdm.tqdm(indices):
            dis_head_layer_list = []
            # 循环每个 head 的特征
            for layer_idx in range(num_layers):
                for head_idx in range(num_heads):
                    # 提取第 head_idx 个 head 的特征
                    I_tr_head = self.I_tr_source[indices_per, layer_idx * num_heads + head_idx, :]  # 假设取第 0 个序列位置的特征，形状 [batch_size, feature_dim]

                    # 使用 KMeans 聚类
                    kmeans_centers = np.mean(I_tr_head, axis=0)
                    
                    results = kmeans(torch.as_tensor(I_tr_head, dtype=torch.float32).unsqueeze(0).cuda()) # (I_tr_head)
                    meanshift_cluster_labels = results.labels.squeeze(0)
                    meanshift_clusters = results.centers.squeeze(0)
                    
                    # 计算类内散度
                    meanshift_clusters = torch.as_tensor(meanshift_clusters, dtype=torch.float32).cuda()
                    I_tr_head = torch.as_tensor(I_tr_head).cuda()
                    intra_cluster_divergence = []
                    for cluster_idx, cluster_center in enumerate(meanshift_clusters):
                        # 获取属于当前聚类的点
                        cluster_points = I_tr_head[meanshift_cluster_labels == cluster_idx]
                        if cluster_points.shape[0] > 0:
                            # 计算这些点到聚类中心的距离和
                            intra_variance_percluster = torch.mean(torch.norm(cluster_points - cluster_center, dim=1))
                            # 保存当前 head 的类内散度
                            intra_cluster_divergence.append(intra_variance_percluster)
                    
                    intra_cluster_divergence_sum = torch.mean(torch.as_tensor(intra_cluster_divergence))
                    intra_cluster_divergences.append(intra_cluster_divergence_sum)
                    
                    # 计算类间散度
                    if meanshift_clusters.shape[0] == 1:
                        inter_cluster_divergence = torch.tensor(0.0).cuda()
                    else:
                        inter_cluster_divergence = self.compute_inter_cluster_divergence_gpu(meanshift_clusters)
                    inter_cluster_divergences.append(inter_cluster_divergence.cpu())
                    
                    # 计算整体散度
                    # kmeans_cluster_labels, kmeans_centers = kmeans(X=I_tr_head, num_clusters=2, distance='euclidean')
                    # cluster_labels = kmeans.fit_predict(I_tr_head)
                    kmeans_centers = torch.as_tensor(kmeans_centers).cuda()
                    difference = I_tr_head - kmeans_centers # 5000,512
                    dis_list = torch.norm(difference, dim=1)
                    global_cluster_divergence = torch.mean(dis_list)
                    global_cluster_divergences.append(global_cluster_divergence)
                    
                    total = inter_cluster_divergence / (intra_cluster_divergence_sum + 1e-8) * global_cluster_divergence
                    dis_head_layer_list.append(total)
                    
                # print(f"layer {layer_idx} done")

            dis_head_layer = torch.as_tensor(dis_head_layer_list)
            dis_head_layer_indices.append(dis_head_layer)
        
        # 计算每个head的方差
        variances_head_layer = torch.var(torch.stack(dis_head_layer_indices), dim=0, unbiased=False)
        sorted_tensor_variance, sorted_indices_variance = torch.sort(variances_head_layer, descending=True)
        
        sorted_tensor_dis_head_layer, sorted_indices_dis_head_layer = torch.sort(torch.stack(dis_head_layer_indices), descending=True, dim=-1)
        
        sorted_indices_dis = set()
        
        for i in range(len(sorted_indices_dis_head_layer)):
            if len(sorted_indices_dis) == 0:
                sorted_indices_dis = set(sorted_indices_dis_head_layer[i].cpu().numpy()[:int(self.args.hard_mask_threshold * len(sorted_indices_dis_head_layer[i]))])
            else:
                sorted_indices_dis = sorted_indices_dis & set(sorted_indices_dis_head_layer[i].cpu().numpy()[:int(self.args.hard_mask_threshold * len(sorted_indices_dis_head_layer[i]))])
                
        sorted_indices_dis = list(sorted_indices_dis)
        
        filtered_indices = list(set(sorted_indices_dis) & set(sorted_indices_variance[:int(self.args.hard_mask_threshold * len(sorted_indices_variance))].numpy()))
        
        # 创建一个全为0的mask
        mask = torch.zeros_like(dis_head_layer)
        
        mask[filtered_indices] = 1
        
        
        
        return mask

    def load_text_init_mask(self,):
            set_seed(2024)
            # 使用 KMeans 聚类            
            if self.args.DATASET_NAME == 'NUSWIDE':    
                kmeans = KMeans(n_clusters=7, seed=42, verbose=False)
                
            if self.args.DATASET_NAME == 'MSCOCO':
                kmeans = KMeans(n_clusters=27, seed=42, verbose=False)
            if self.args.DATASET_NAME == 'MIRFlickr':
                kmeans = KMeans(n_clusters=8, seed=42, verbose=False)

            num_heads = 8 # 8
            num_layers = 12 # 12

            # 初始化用于存储散度的列表
            intra_cluster_divergences = []
            inter_cluster_divergences = []
            global_cluster_divergences = []
            
            train_num = self.T_tr_source.shape[0]
            # 生成从 1 到 train_num 的列表并打乱
            indices_total = np.arange(0, train_num)  # 生成从 1 到 train_num 的数组
            np.random.shuffle(indices_total)  # 对数组进行随机打乱
            indices = []
            
            # 随机选择 train_num 个样本
            chunk_num = math.ceil(train_num / 5)
            for i in range(5):            
                indices.append(indices_total[i * chunk_num:(i+1) * chunk_num])   
            
            # 循环每个样本
            dis_head_layer_indices = []
            for indices_per in tqdm.tqdm(indices):
                dis_head_layer_list = []
                # 循环每个 head 的特征
                for layer_idx in range(num_layers):
                    for head_idx in range(num_heads):
                        # 提取第 head_idx 个 head 的特征
                        T_tr_head = self.T_tr_source[indices_per, layer_idx * num_heads + head_idx, :]  # 假设取第 0 个序列位置的特征，形状 [batch_size, feature_dim]

                        # 使用 KMeans 聚类
                        kmeans_centers = np.mean(T_tr_head, axis=0)
                        
                        results = kmeans(torch.as_tensor(T_tr_head, dtype=torch.float32).unsqueeze(0).cuda()) # (I_tr_head)
                        meanshift_cluster_labels = results.labels.squeeze(0)
                        meanshift_clusters = results.centers.squeeze(0)
                        
                        # 计算类内散度
                        meanshift_clusters = torch.as_tensor(meanshift_clusters, dtype=torch.float32).cuda()
                        T_tr_head = torch.as_tensor(T_tr_head).cuda()
                        intra_cluster_divergence = []
                        for cluster_idx, cluster_center in enumerate(meanshift_clusters):
                            # 获取属于当前聚类的点
                            cluster_points = T_tr_head[meanshift_cluster_labels == cluster_idx]
                            if cluster_points.shape[0] > 0:
                                # 计算这些点到聚类中心的距离和
                                intra_variance_percluster = torch.mean(torch.norm(cluster_points - cluster_center, dim=1))
                                # 保存当前 head 的类内散度
                                intra_cluster_divergence.append(intra_variance_percluster)
                        
                        intra_cluster_divergence_sum = torch.mean(torch.as_tensor(intra_cluster_divergence))
                        intra_cluster_divergences.append(intra_cluster_divergence_sum)
                        
                        # 计算类间散度
                        if meanshift_clusters.shape[0] == 1:
                            inter_cluster_divergence = torch.tensor(0.0).cuda()
                        else:
                            inter_cluster_divergence = self.compute_inter_cluster_divergence_gpu(meanshift_clusters)
                        inter_cluster_divergences.append(inter_cluster_divergence.cpu())
                        
                        # 计算整体散度
                        # kmeans_cluster_labels, kmeans_centers = kmeans(X=I_tr_head, num_clusters=2, distance='euclidean')
                        # cluster_labels = kmeans.fit_predict(I_tr_head)
                        kmeans_centers = torch.as_tensor(kmeans_centers).cuda()
                        difference = T_tr_head - kmeans_centers # 5000,512
                        dis_list = torch.norm(difference, dim=1)
                        global_cluster_divergence = torch.mean(dis_list)
                        global_cluster_divergences.append(global_cluster_divergence)
                        
                        total = inter_cluster_divergence / (intra_cluster_divergence_sum + 1e-8) * global_cluster_divergence
                        dis_head_layer_list.append(total)
                        

                dis_head_layer = torch.as_tensor(dis_head_layer_list)
                dis_head_layer_indices.append(dis_head_layer)
            
            # 计算每个head的方差
            variances_head_layer = torch.var(torch.stack(dis_head_layer_indices), dim=0, unbiased=False)
            sorted_tensor_variance, sorted_indices_variance = torch.sort(variances_head_layer, descending=True)
            
            sorted_tensor_dis_head_layer, sorted_indices_dis_head_layer = torch.sort(torch.stack(dis_head_layer_indices), descending=True, dim=-1)

            sorted_indices_dis = set()
            
            for i in range(len(sorted_indices_dis_head_layer)):
                if len(sorted_indices_dis) == 0:
                    sorted_indices_dis = set(sorted_indices_dis_head_layer[i].cpu().numpy()[:int(self.args.hard_mask_threshold * len(sorted_indices_dis_head_layer[i]))])
                else:
                    sorted_indices_dis = sorted_indices_dis & set(sorted_indices_dis_head_layer[i].cpu().numpy()[:int(self.args.hard_mask_threshold * len(sorted_indices_dis_head_layer[i]))])
                    
            sorted_indices_dis = list(sorted_indices_dis)
            
            filtered_indices = list(set(sorted_indices_dis) & set(sorted_indices_variance[:int(self.args.hard_mask_threshold * len(sorted_indices_variance))].numpy()))
            
            # 创建一个全为0的mask
            mask = torch.zeros_like(dis_head_layer)
            
            mask[filtered_indices] = 1
            
            return mask
    
    def sparse_softmax(self, input_tensor):
        
        sorted_indices = torch.argsort(input_tensor, descending=True)
        # half_size = len(tensor) // 2
        top_percent_indices = sorted_indices[:int(len(input_tensor)*self.args.sparse_softmax_threshold)]
        
        # 创建 mask
        mask = torch.zeros_like(input_tensor, dtype=torch.float32)
        mask[top_percent_indices] = 1
        input_tensor = input_tensor * mask
        
        # 创建掩码：标记非零元素
        mask = input_tensor != 0  # True 表示非零元素，False 表示零元素
        
        # mask = input_tensor > 1  # True 表示非零元素，False 表示零元素
        
        # 对非零元素进行 Softmax 计算
        # 提取非零元素
        nonzero_elements = input_tensor[mask]
        
        # # 对非零元素应用 Softmax
        # nonzero_softmax = F.softmax(nonzero_elements, dim=0)
        
        # 创建一个与原张量相同形状的张量，用于存放结果
        # result = torch.ones_like(input_tensor) * (-torch.inf)
        result = torch.ones_like(input_tensor) * 0
        
        # 将 Softmax 结果放回对应位置
        result[mask] = nonzero_elements
        
        return result
    
    def contrastiveLoss(self, emb_i, emb_j, temperature=0.5):	
    
        z_i = F.normalize(emb_i, dim=1)     # (bs, dim)  --->  (bs, dim)
        z_j = F.normalize(emb_j, dim=1)     # (bs, dim)  --->  (bs, dim)
        
        self.batch_size = z_i.shape[0]
        self.negatives_mask = (~torch.eye(self.batch_size * 2, self.batch_size * 2, dtype=bool, device=z_i.device)).float()
        self.temperature = torch.tensor(temperature, device=z_i.device)
        representations = torch.cat([z_i, z_j], dim=0)          # repre: (2*bs, dim)
        similarity_matrix = F.cosine_similarity(representations.unsqueeze(1), representations.unsqueeze(0), dim=2)      # simi_mat: (2*bs, 2*bs)
        sim_ij = torch.diag(similarity_matrix, self.batch_size)         # bs
        sim_ji = torch.diag(similarity_matrix, -self.batch_size)        # bs
        positives = torch.cat([sim_ij, sim_ji], dim=0)                  # 2*bs
        nominator = torch.exp(positives / self.temperature)             # 2*bs
        denominator = self.negatives_mask * torch.exp(similarity_matrix / self.temperature)             # 2*bs, 2*bs
        loss_partial = -torch.log(nominator / torch.sum(denominator, dim=1))        # 2*bs
        loss = torch.sum(loss_partial) / (2 * self.batch_size)
        return loss
    

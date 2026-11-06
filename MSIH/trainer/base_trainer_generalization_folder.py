import copy
import numpy as np
import datetime
import pickle
import os
import re
import os.path as osp

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.multiprocessing
# torch.multiprocessing.set_sharing_strategy('file_system')


from dataset.load_data import load_dataset, load_dataset_chunk, load_dataset_generalization, load_dataset_path, load_split_index
from dataset.dataset import CustomDataSet, OverallDataSet, FolderDataset
# from models.model_test import ImgNet, TxtNet, ImgNet_org, TxtNet_org
from mtils.utils import calculate_top_map_cuda, compress_cuda, compress_dataloader_cuda, compress_feat_cuda, calculate_top_map_cosine_cuda, compress_ca_cuda, compress_generalization_cuda, compress_generalization_trans_cuda


class BaseTrainer:
    def __init__(self, args):
        self.args = args
        
        # 加载数据集样本路径
        self.data_paths = load_dataset_path(dataset_name=self.args.DATASET_NAME)
        self.data_split_index = load_split_index(dataset_name=self.args.DATASET_NAME, folder_num=self.args.folder_num, folder_type=self.args.folder_type)
        self.data_paths_split = {}
        for folder_id, folder_content in self.data_split_index.items():
            self.data_paths_split[folder_id] = {}
            for k, v in folder_content.items():
                self.data_paths_split[folder_id][k] = list(np.array(self.data_paths)[v])
        
        self.dataset_split = {}
        for folder_id, folder_content in self.data_paths_split.items():
            self.dataset_split[folder_id] = {}
            for k, v in folder_content.items():
                self.dataset_split[folder_id][k] = FolderDataset(v)
            
        self.dataloader_split = {}
        for folder_id, folder_content in self.dataset_split.items():
            self.dataloader_split[folder_id] = {}
            for k, v in folder_content.items():
                if 'train' in k:
                    self.dataloader_split[folder_id][k] = DataLoader(v, batch_size=self.args.BATCH_SIZE_TRAIN, shuffle=True, num_workers=self.args.NUM_WORKERS, pin_memory=True)
                else:
                    self.dataloader_split[folder_id][k] = DataLoader(v, batch_size=self.args.BATCH_SIZE_TEST, shuffle=False, num_workers=self.args.NUM_WORKERS, pin_memory=True)


    
    def train(self):

        pass
    
    def eval_performance_feat(self):
        if self.args.Trainer_Type == 'Trainer_NoTraining_Feat':
            # re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L = compress_feat_cuda(self.database_dataloader, self.test_dataloader, self.ImgNet, self.TxtNet)
            re_BI = self.I_db_feat.cuda()
            re_BT = self.T_db_feat.cuda()
            re_L = self.L_db.cuda()
            qu_BI = self.I_te_feat.cuda()
            qu_BT = self.T_te_feat.cuda()
            qu_L = self.L_te.cuda()
            
            # MAP_I2T = calculate_top_map_cosine_cuda(qu_B=qu_BI, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=50)
            # MAP_T2I = calculate_top_map_cosine_cuda(qu_B=qu_BT, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=50)
            # MAP_I2I = calculate_top_map_cosine_cuda(qu_B=qu_BI, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=50)
            # MAP_T2T = calculate_top_map_cosine_cuda(qu_B=qu_BT, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=50)
            # now = datetime.datetime.now()
            # print('[%s %s] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, MAP_I2T, MAP_T2I, MAP_I2I, MAP_T2T))
            
        else:
            re_BI = torch.sum(self.I_db, dim=1).cuda()
            re_BT = torch.sum(self.T_db, dim=1).cuda()
            re_L = self.L_db.cuda()
            qu_BI = torch.sum(self.I_te,dim=1).cuda()
            qu_BT = torch.sum(self.T_te, dim=1).cuda()
            qu_L = self.L_te.cuda()
            
            # MAP_I2T = calculate_top_map_cosine_cuda(qu_B=qu_BI, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=50)
            # MAP_T2I = calculate_top_map_cosine_cuda(qu_B=qu_BT, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=50)
            # MAP_I2I = calculate_top_map_cosine_cuda(qu_B=qu_BI, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=50)
            # MAP_T2T = calculate_top_map_cosine_cuda(qu_B=qu_BT, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=50)
            # now = datetime.datetime.now()
            # print('[%s %s] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, MAP_I2T, MAP_T2I, MAP_I2I, MAP_T2T))
            
        MAP_I2T = calculate_top_map_cosine_cuda(qu_B=qu_BI, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=50)
        MAP_T2I = calculate_top_map_cosine_cuda(qu_B=qu_BT, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=50)
        MAP_I2I = calculate_top_map_cosine_cuda(qu_B=qu_BI, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=50)
        MAP_T2T = calculate_top_map_cosine_cuda(qu_B=qu_BT, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=50)
        now = datetime.datetime.now()
        print('[%s %s] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, MAP_I2T, MAP_T2I, MAP_I2I, MAP_T2T))
    
    def eval_performance_map(self):
        self.ImgNet.eval().cuda()
        self.TxtNet.eval().cuda()
        
        if self.args.Trainer_Type == 'Trainer_Global':
            re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L = compress_feat_cuda(self.database_dataloader, self.test_dataloader, self.ImgNet, self.TxtNet)
        else:
            re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L = compress_ca_cuda(self.database_dataloader, self.test_dataloader, self.prompts, self.ImgNet, self.TxtNet)
        MAP_I2T = calculate_top_map_cuda(qu_B=qu_BI, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=self.args.MAP_Topk)
        MAP_T2I = calculate_top_map_cuda(qu_B=qu_BT, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=self.args.MAP_Topk)
        MAP_I2I = calculate_top_map_cuda(qu_B=qu_BI, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=self.args.MAP_Topk)
        MAP_T2T = calculate_top_map_cuda(qu_B=qu_BT, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=self.args.MAP_Topk)
        # now = datetime.datetime.now()
        # print('[%s %s-%d] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, MAP_I2T, MAP_T2I, MAP_I2I, MAP_T2T))
        return MAP_I2T, MAP_T2I, MAP_I2I, MAP_T2T

    def performance_eval_generalization(self, topk=None):
        self.ImgNet.eval().cuda()
        self.TxtNet.eval().cuda()

        re_BI_source, re_BT_source, re_L_source, qu_BI_source, qu_BT_source, qu_L_source = compress_generalization_cuda(self.database_dataloader_source, self.test_dataloader_source, self.ImgNet, self.TxtNet)
        
        re_BI_target, re_BT_target, re_L_target, qu_BI_target, qu_BT_target, qu_L_target = compress_generalization_cuda(self.database_dataloader_target, self.test_dataloader_target, self.ImgNet, self.TxtNet)

        MAP_I2T_source = calculate_top_map_cuda(qu_B=qu_BI_source, re_B=re_BT_source, qu_L=qu_L_source, re_L=re_L_source, topk=topk)
        MAP_T2I_source = calculate_top_map_cuda(qu_B=qu_BT_source, re_B=re_BI_source, qu_L=qu_L_source, re_L=re_L_source, topk=topk)
        MAP_I2I_source = calculate_top_map_cuda(qu_B=qu_BI_source, re_B=re_BI_source, qu_L=qu_L_source, re_L=re_L_source, topk=topk)
        MAP_T2T_source = calculate_top_map_cuda(qu_B=qu_BT_source, re_B=re_BT_source, qu_L=qu_L_source, re_L=re_L_source, topk=topk)
        
        MAP_I2T_target = calculate_top_map_cuda(qu_B=qu_BI_target, re_B=re_BT_target, qu_L=qu_L_target, re_L=re_L_target, topk=topk)
        MAP_T2I_target = calculate_top_map_cuda(qu_B=qu_BT_target, re_B=re_BI_target, qu_L=qu_L_target, re_L=re_L_target, topk=topk)
        MAP_I2I_target = calculate_top_map_cuda(qu_B=qu_BI_target, re_B=re_BI_target, qu_L=qu_L_target, re_L=re_L_target, topk=topk)
        MAP_T2T_target = calculate_top_map_cuda(qu_B=qu_BT_target, re_B=re_BT_target, qu_L=qu_L_target, re_L=re_L_target, topk=topk)

        return MAP_I2T_source, MAP_T2I_source, MAP_I2I_source, MAP_T2T_source, MAP_I2T_target, MAP_T2I_target, MAP_I2I_target, MAP_T2T_target

    def performance_eval_generalization_trans(self, topk=None):
        self.ImgNet.eval().cuda()
        self.TxtNet.eval().cuda()
        
        # for name, param in self.ImgNet.hash.named_parameters():
        #     print(f"hash Name: {name}, Param: {param}")
            
        # for name, param in self.ImgNet.mask.named_parameters():
        #     print(f"mask Name: {name}, Param: {param}")
            
        re_BI_source, re_BT_source, re_L_source, qu_BI_source, qu_BT_source, qu_L_source = compress_generalization_trans_cuda(self.database_dataloader_source, self.test_dataloader_source, self.ImgNet, self.TxtNet)
        
        re_BI_target, re_BT_target, re_L_target, qu_BI_target, qu_BT_target, qu_L_target = compress_generalization_trans_cuda(self.database_dataloader_target, self.test_dataloader_target, self.ImgNet, self.TxtNet)

        MAP_I2T_source = calculate_top_map_cuda(qu_B=qu_BI_source, re_B=re_BT_source, qu_L=qu_L_source, re_L=re_L_source, topk=topk)
        MAP_T2I_source = calculate_top_map_cuda(qu_B=qu_BT_source, re_B=re_BI_source, qu_L=qu_L_source, re_L=re_L_source, topk=topk)
        MAP_I2I_source = calculate_top_map_cuda(qu_B=qu_BI_source, re_B=re_BI_source, qu_L=qu_L_source, re_L=re_L_source, topk=topk)
        MAP_T2T_source = calculate_top_map_cuda(qu_B=qu_BT_source, re_B=re_BT_source, qu_L=qu_L_source, re_L=re_L_source, topk=topk)
        
        MAP_I2T_target = calculate_top_map_cuda(qu_B=qu_BI_target, re_B=re_BT_target, qu_L=qu_L_target, re_L=re_L_target, topk=topk)
        MAP_T2I_target = calculate_top_map_cuda(qu_B=qu_BT_target, re_B=re_BI_target, qu_L=qu_L_target, re_L=re_L_target, topk=topk)
        MAP_I2I_target = calculate_top_map_cuda(qu_B=qu_BI_target, re_B=re_BI_target, qu_L=qu_L_target, re_L=re_L_target, topk=topk)
        MAP_T2T_target = calculate_top_map_cuda(qu_B=qu_BT_target, re_B=re_BT_target, qu_L=qu_L_target, re_L=re_L_target, topk=topk)

        return MAP_I2T_source, MAP_T2I_source, MAP_I2I_source, MAP_T2T_source, MAP_I2T_target, MAP_T2I_target, MAP_I2I_target, MAP_T2T_target
    
    def eval_performance(self):
        self.ImgNet.eval().cuda()
        self.TxtNet.eval().cuda()
        
        if self.args.Trainer_Type == 'Trainer_Global':
            re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L = compress_feat_cuda(self.database_dataloader, self.test_dataloader, self.ImgNet, self.TxtNet)
        else:
            re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L = compress_cuda(self.database_dataloader, self.test_dataloader, self.ImgNet, self.TxtNet)
        MAP_I2T = calculate_top_map_cuda(qu_B=qu_BI, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=50)
        MAP_T2I = calculate_top_map_cuda(qu_B=qu_BT, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=50)
        MAP_I2I = calculate_top_map_cuda(qu_B=qu_BI, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=50)
        MAP_T2T = calculate_top_map_cuda(qu_B=qu_BT, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=50)
        now = datetime.datetime.now()
        print('[%s %s-%d] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, MAP_I2T, MAP_T2I, MAP_I2I, MAP_T2T))

    def eval_performance_chunk(self):
        
        qu_BI, qu_BT, qu_L = compress_dataloader_cuda(self.test_dataloader, self.ImgNet, self.TxtNet)
        re_BI = []
        re_BT = []
        re_L = []
        for chunk_name in ['chunk1', 'chunk2', 'chunk3']:
            data_img, data_txt, data_label = load_dataset_chunk(dataset_name='NUSWIDE', chunk_name=chunk_name, isLabel=True)
            data_img = data_img[:, self.layer_image, :,:][:, :, self.head_image,:]
            data_txt = data_txt[:, self.layer_text, :,:][:, :, self.head_text,:]
            data_img = data_img.view(data_img.shape[0], -1, data_img.shape[-1])
            data_txt  = data_txt .view(data_txt.shape[0], -1, data_txt.shape[-1])
            
            database_dataset = CustomDataSet(images=data_img, texts=data_txt, labels=data_label)
            database_dataloader_chunk =  DataLoader(dataset=database_dataset, batch_size=self.args.BATCH_SIZE_TEST, shuffle=False, num_workers=4)             
            re_BI_c, re_BT_c, re_L_c = compress_dataloader_cuda(database_dataloader_chunk, self.ImgNet, self.TxtNet)
            re_BI.append(re_BI_c)
            re_BT.append(re_BT_c)
            re_L.append(re_L_c)
        
        re_BI = torch.cat(re_BI, dim=0)
        re_BT = torch.cat(re_BT, dim=0)
        re_L = torch.cat(re_L, dim=0)
        
        MAP_I2T = calculate_top_map_cuda(qu_B=qu_BI, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=50)
        MAP_T2I = calculate_top_map_cuda(qu_B=qu_BT, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=50)
        MAP_I2I = calculate_top_map_cuda(qu_B=qu_BI, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=50)
        MAP_T2T = calculate_top_map_cuda(qu_B=qu_BT, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=50)
        now = datetime.datetime.now()
        print('[%s %s-%d] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, MAP_I2T, MAP_T2I, MAP_I2I, MAP_T2T))
        
        pass

    def save_checkpoints(self, step, best=False, path = None):

        file_name = '%s_%d_bit_latest.pth' % (self.opt.data_name, self.opt.bit)
        if best:
            file_name = 'DGCPN_%s_%d_bit_best_epoch.pth' % (self.opt.data_name, self.opt.bit)

        if path:
            ckp_path = os.path.join(path, file_name)
        else:
            ckp_path = os.path.join(self.opt.save_model_path, file_name)
        # ckp_path = osp.join(self.opt.save_model_path, file_name)
        obj = {
            'ImgNet': self.CodeNet_I.state_dict(),
            'TxtNet': self.CodeNet_T.state_dict(),
        }
        torch.save(obj, ckp_path)
        self.logger.info('**********Save the trained model successfully.**********')

    def load_checkpoints(self):
        file_name = '%s_%d_bit_best_epoch.pth' % (self.opt.data_name, self.opt.bit)
        ckp_path = os.path.join(self.opt.save_model_path, file_name)
        try:
            obj = torch.load(ckp_path, map_location=lambda storage, loc: storage.cuda())
            self.logger.info('**************** Load checkpoint %s ****************' % ckp_path)
        except IOError:
            self.logger.error('********** No checkpoint %s!*********' % ckp_path)
            return
        self.CodeNet_I.load_state_dict(obj['ImgNet'])
        self.CodeNet_T.load_state_dict(obj['TxtNet'])
        self.logger.info('********** The loaded model has been trained for %d epochs.*********' % obj['step'])

if __name__ == '__main__':

    pass


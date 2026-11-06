import copy
import numpy as np
import os.path as osp
import datetime
import pickle
import os
import re
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.multiprocessing
# torch.multiprocessing.set_sharing_strategy('file_system')


from dataset.load_data import load_dataset, load_dataset_chunk
from dataset.dataset import CustomDataSet
# from models.model_test import ImgNet, TxtNet, ImgNet_org, TxtNet_org
from mtils.utils import calculate_top_map_cuda, compress_cuda, compress_dataloader_cuda



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs", type=str)
    parser.add_argument("--SEED", default=2024, type=int)
    parser.add_argument("--ROOT", default='', type=str)
    parser.add_argument("--SHUFFLE", default=True, type=bool)
    parser.add_argument("--EVAL_INTERVAL", default=5, type=int)
    parser.add_argument("--OUTPUT_PATH", default='', type=str)
    parser.add_argument("--MODEL_CKPT_PATH", default='', type=str)
    
    parser.add_argument("--DATASET_NAME", default='MSCOCO', type=str, help='MIRFlickr, NUSWIDE, MSCOCO')
    parser.add_argument("--FILE_TYPE", default='feature', type=str, help='attn, cls_attn, feature, mlp')
    parser.add_argument("--BATCH_SIZE_TRAIN", default=128, type=int, help='128, 256, 512')
    parser.add_argument("--BATCH_SIZE_TEST", default=2048, type=int, help='')
    
    parser.add_argument("--NUM_LAYER", default=1, type=int, help='')
    parser.add_argument("--NHEAD", default=1, type=int, help='4, 8')
    parser.add_argument("--DROPOUT", default=0.5, type=float, help='0.1, 0.5')
    parser.add_argument("--ACT", default='gelu', type=str, help='gelu, relu')
    
    parser.add_argument("--IMG_HIDDEN_DIM", default=[512, 256], type=list, help='')
    parser.add_argument("--TXT_HIDDEN_DIM", default=[512, 256], type=list, help='')
    
    parser.add_argument("--MODEL_NAME", default='', type=str, help='')
    parser.add_argument("--CODE_LEN", default=16, type=int, help='16, 32, 64, 128')
    parser.add_argument("--EPOCHS", default=100, type=int, help='100')
    parser.add_argument("--TEMPERATURE", default=0.3, type=float, help='')
    parser.add_argument("--LR", default=1e-3, type=float, help='')
    parser.add_argument("--WD", default=1e-5, type=float, help='')

    parser.add_argument("--Recall_Topk", default=1000, type=int, help='')
    args = parser.parse_args()
    return args

class Evaluatolr:
    def __init__(self, args) -> None:
        
        self.args = args
        # 加载训练数据
        self.I_tr, self.T_tr, self.L_tr = load_dataset(dataset_name=self.args.DATASET_NAME, file_type=self.args.FILE_TYPE, data_type='train')
        # 加载测试数据
        self.I_te, self.T_te, self.L_te = load_dataset(dataset_name=self.args.DATASET_NAME, file_type=self.args.FILE_TYPE, data_type='test')
        # 加载数据库
        if self.args.DATASET_NAME != 'NUSWIDE' or  (self.args.DATASET_NAME == 'NUSWIDE' and self.args.FILE_TYPE != 'attn'):
            self.I_db, self.T_db, self.L_db = load_dataset(dataset_name=self.args.DATASET_NAME, file_type=self.args.FILE_TYPE, data_type='database')
        
        # self.I_db, self.L_db = load_dataset(dataset_name=self.args.DATASET_NAME, file_type=self.args.FILE_TYPE, data_type='database', modal='img')
        # self.I_db = torch.sum(self.I_db[:,-1:,:,:], dim=[1,2])
        # self.T_db, self.L_db = load_dataset(dataset_name=self.args.DATASET_NAME, file_type=self.args.FILE_TYPE, data_type='database', modal='txt')
        # self.T_db = torch.sum(self.T_db[:,-1:,:,:], dim=[1,2])
        
        # self.I_te = torch.sum(self.I_te[:,-1:,:,:], dim=[1,2])
        # self.T_te = torch.sum(self.T_te[:,-1:,:,:], dim=[1,2])
        
        # self.I_db = self.I_db[:,-1,-1,:]
        # self.T_db = self.T_db[:,-1,-1,:]
        # self.I_te = self.I_te[:,-1,-1,:]
        # self.T_te = self.T_te[:,-1,-1,:]
        
        
        self.I_db, self.L_db = load_dataset(dataset_name=self.args.DATASET_NAME, file_type=self.args.FILE_TYPE, data_type='database', modal='img')
        # self.I_db = torch.sum(self.I_db, dim=[1, 2])[:10000]
        self.T_db, self.L_db = load_dataset(dataset_name=self.args.DATASET_NAME, file_type=self.args.FILE_TYPE, data_type='database', modal='txt')
        # self.T_db = torch.sum(self.T_db, dim=[1, 2])[:10000]
        # self.L_db = self.L_db[:10000]
        
        # self.I_te = torch.sum(self.I_te, dim=[1, 2])
        # self.T_te = torch.sum(self.T_te, dim=[1, 2])
        
        
        # self.I_te_mlp, self.T_te_mlp, self.L_te = load_dataset(dataset_name=self.args.DATASET_NAME, file_type='mlp', data_type='test')
        
        # self.I_te_mlp = torch.sum(self.I_te_mlp, dim=1)
        # self.T_te_mlp = torch.sum(self.T_te_mlp, dim=1)
        # self.I_te_mlp = torch.sum(self.I_te_mlp, dim=1)
        # self.T_te_mlp = torch.sum(self.T_te_mlp, dim=1)
        # self.I_db_mlp, self.T_db_mlp, self.L_db = load_dataset(dataset_name=self.args.DATASET_NAME, file_type='mlp', data_type='database')
        # self.I_db_mlp = torch.sum(self.I_db_mlp, dim=1)
        # self.T_db_mlp = torch.sum(self.T_db_mlp, dim=1)
        
        # self.I_te = self.I_te + self.I_te_mlp
        # self.T_te = self.T_te + self.T_te_mlp
        
        # self.I_db = self.I_db + self.I_db_mlp
        # self.T_db = self.T_db + self.T_db_mlp
        
        # self.I_te = self.I_te_mlp
        # self.T_te = self.T_te_mlp
        
        # self.I_db = self.I_db_mlp
        # self.T_db = self.T_db_mlp
        
        
    def eval(self):
        # re_BI, re_BT, re_L, qu_BI, qu_BT, qu_L = compress_cuda(self.database_dataloader, self.test_dataloader, self.ImgNet, self.TxtNet)
        re_BI = torch.sign(self.I_db).cuda()
        re_BT = torch.sign(self.T_db).cuda()
        re_L = self.L_db.cuda()
        
        qu_BI = torch.sign(self.I_te).cuda()
        qu_BT = torch.sign(self.T_te).cuda()
        qu_L = self.L_te.cuda()
        
        MAP_I2T = calculate_top_map_cuda(qu_B=qu_BI, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=50)
        MAP_T2I = calculate_top_map_cuda(qu_B=qu_BT, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=50)
        MAP_I2I = calculate_top_map_cuda(qu_B=qu_BI, re_B=re_BI, qu_L=qu_L, re_L=re_L, topk=50)
        MAP_T2T = calculate_top_map_cuda(qu_B=qu_BT, re_B=re_BT, qu_L=qu_L, re_L=re_L, topk=50)
        now = datetime.datetime.now()
        print('[%s %s-%d] MAP@I2T = %.4f, MAP@T2I = %.4f, MAP@I2I = %.4f, MAP@T2T = %.4f' % (now.strftime("%Y-%m-%d %H:%M:%S"), self.args.DATASET_NAME, self.args.CODE_LEN, MAP_I2T, MAP_T2I, MAP_I2I, MAP_T2T))
        

if __name__ == '__main__':
    args = parse_args()
    evaluator = Evaluatolr(args)
    evaluator.eval()
        

    

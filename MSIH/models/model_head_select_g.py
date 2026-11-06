import torch
import math
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import torch.nn.functional as F


from collections import OrderedDict
import pickle
from pathlib import Path
from dataset.load_data import read_yaml
import numpy as np

from models.transformer import TransformerEncoderLayerwithAttn, TransformerEncoderwithAttn

class PositionalEncoding(nn.Module):
    r"""Inject some information about the relative or absolute position of the tokens
        in the sequence. The positional encodings have the same dimension as
        the embeddings, so that the two can be summed. Here, we use sine and cosine
        functions of different frequencies.
    .. math::
        \text{PosEncoder}(pos, 2i) = sin(pos/10000^(2i/d_model))
        \text{PosEncoder}(pos, 2i+1) = cos(pos/10000^(2i/d_model))
        \text{where pos is the word position and i is the embed idx)
    Args:
        d_model: the embed dim (required).
        dropout: the dropout value (default=0.1).
        max_len: the max. length of the incoming sequence (default=5000).
    Examples:
        pos_encoder = PositionalEncoding(d_model)
    Refer:
        https://github.com/pytorch/examples/blob/master/word_language_model/model.py
    """

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        r"""Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model (required).
        Shape:
            x: [sequence length, batch size, embed dim]
            output: [sequence length, batch size, embed dim]
        Examples:
            output = pos_encoder(x)
        """

        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class MLP(nn.Module):
    def __init__(self, hidden_dim=[1000, 2048, 512], act=nn.Tanh()):
        super(MLP, self).__init__()
        self.input_dim = hidden_dim[0]
        self.hidden_dim = hidden_dim

        orderedDict = OrderedDict()
        for i in range(len(hidden_dim) - 1):
            index = i + 1
            orderedDict['linear' + str(index)] = nn.Linear(self.hidden_dim[i], self.hidden_dim[i + 1])
            orderedDict['bn' + str(index)] = nn.BatchNorm1d(self.hidden_dim[i + 1])
            orderedDict['act' + str(index)] = act

        self.mlp = nn.Sequential(orderedDict)
        # self._initialize()

    def _initialize(self):
        nn.init.xavier_normal_(self.mlp.linear1.weight.data)
        nn.init.xavier_normal_(self.mlp.linear2.weight.data)

    def forward(self, x):
        return self.mlp(x)
    
class MLP_conv(nn.Module):
    def __init__(self, hidden_dim=[1000, 2048, 512], act=nn.Tanh()):
        super(MLP_conv, self).__init__()
        self.input_dim = hidden_dim[0]
        self.hidden_dim = hidden_dim

        orderedDict = OrderedDict()
        for i in range(len(hidden_dim) - 1):
            index = i + 1
            orderedDict['linear' + str(index)] = nn.Conv2d(self.hidden_dim[i], self.hidden_dim[i + 1], kernel_size=1, stride=1, padding=0)
            orderedDict['bn' + str(index)] = nn.BatchNorm2d(self.hidden_dim[i + 1])
            orderedDict['act' + str(index)] = act

        self.mlp = nn.Sequential(orderedDict)
        # self._initialize()

    def _initialize(self):
        nn.init.xavier_normal_(self.mlp.linear1.weight.data)
        nn.init.xavier_normal_(self.mlp.linear2.weight.data)

    def forward(self, x):
        b, s, c = x.shape
        x = x.view(b, c, 1, s)
        x = self.mlp(x)
        x = x.view(b, s, self.hidden_dim[-1])
        return x



"""尝试不同的特征的对比损失"""

class DynamicAttention(nn.Module):
    def __init__(self, input_dim, num_heads):
        super(DynamicAttention, self).__init__()
        # self.fc = nn.Linear(input_dim, num_heads)  # 映射到 num_heads 的权重
        self.fc = nn.Sequential(
            nn.Linear(input_dim, input_dim*4),
            # nn.BatchNorm1d(input_dim*4),
            # nn.ReLU(),
            nn.Tanh(),
            nn.Linear(input_dim*4, num_heads),
        ) 
        self.softmax = nn.Softmax(dim=-1)  # 权重归一化

    def forward(self, x):
        weights = self.fc(x)  # 计算权重
        weights = self.softmax(weights)  # 转为概率分布
        return weights  # 返回权重

class MaskModule(nn.Module):
    def __init__(self, num_heads):
        super(MaskModule, self).__init__()
        # self.fc = nn.Linear(input_dim, num_heads)  # 映射到 num_heads 的权重
        
        self.mask = nn.Parameter(torch.ones(num_heads)) 
        # self.softmax = nn.Softmax()  # 权重归一化

    def forward(self, x):
        # mask = self.mask.clone()
        # mask_nozero_idx = mask != 0
        # masked_nozero_element = mask[mask_nozero_idx]
        # softmax_values = F.softmax(masked_nozero_element, dim=0)
        # mask[mask_nozero_idx] = softmax_values
        
        # mask = self.softmax(self.mask)
        mask = F.softmax(self.mask, 0)
        # mask = self.mask
        mask = mask.unsqueeze(0).unsqueeze(-1)
        x = x * mask  # 转为概率分布
        return x  # 返回权重

"""
选中的head进行token级别的mixup,生成增强数据
"""

class ImgNet(nn.Module):
    def __init__(self, args=None):
        super(ImgNet, self).__init__()
        self.args = args
        self.device = torch.device(getattr(args, 'device', 'cuda'))
        self.alpha = 1.0
        # self.txt_hidden_dim = self.args.TXT_HIDDEN_DIM
        # self.common_dim = self.txt_hidden_dim[-1]
        self.common_dim = 512
        self.code_len = self.args.CODE_LEN
        # self.code_len = 16
        
        self.num_layer = self.args.NUM_LAYER
        self.nhead = self.args.NHEAD
        self.dropout = self.args.DROPOUT
        self.act = self.args.ACT
        # self.num_layer = 1
        # self.nhead = 1
        # self.dropout = 0.5
        # self.act = 'gelu'
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.common_dim))
        self.textPosEncoder = PositionalEncoding(d_model=self.common_dim, dropout=self.dropout)
        # textEncoderLayer = TransformerEncoderLayer(d_model=self.common_dim,
        #                                             nhead=self.nhead,
        #                                             dim_feedforward=self.common_dim,
        #                                             activation=self.act,
        #                                             dropout=self.dropout)
        crossEncoderLayer = TransformerEncoderLayerwithAttn(d_model=self.common_dim,
                                                    nhead=self.nhead,
                                                    dim_feedforward=self.common_dim,
                                                    activation=self.act,
                                                    dropout=self.dropout)
        crossEncoderNorm = nn.LayerNorm(normalized_shape=self.common_dim)
        self.ln = nn.LayerNorm(normalized_shape=self.common_dim)
        self.bn = nn.BatchNorm1d(num_features=self.common_dim)
        # self.textTransformerEncoder = TransformerEncoder(encoder_layer=textEncoderLayer, num_layers=self.num_layer, norm=textEncoderNorm)
        self.TransformerEncoder = TransformerEncoderwithAttn(encoder_layer=crossEncoderLayer, num_layers=self.num_layer, norm=crossEncoderNorm)
        
        self.hash = nn.Sequential(
            nn.Linear(self.common_dim, self.common_dim*2),
            nn.BatchNorm1d(self.common_dim*2),
            nn.ReLU(),
            nn.Linear(self.common_dim*2, self.code_len),
        )  
        
        self.restore_hash = nn.Sequential(
            nn.Linear(self.code_len, self.common_dim*2),
            nn.BatchNorm1d(self.common_dim*2),
            nn.ReLU(),
            nn.Linear(self.common_dim*2, 512),
        ) 
        
        # self.hash = nn.Sequential(
        #     nn.BatchNorm1d(self.common_dim),
        #     nn.ReLU(),
        #     nn.Linear(self.common_dim, self.code_len),
        # )  
        
        # self.restore_hash = nn.Sequential(
        #     nn.BatchNorm1d(self.code_len),
        #     nn.ReLU(),
        #     nn.Linear(self.code_len, self.common_dim),
        # )  
        
        # GZSL入口跳过未参与前向计算的标签词向量加载。
        if not getattr(args, 'GZSL', False):
            self.word_embedding = torch.as_tensor(self.load_word_embedding(), dtype=torch.float32).to(self.device)
        
        self.imgMLP = MLP(hidden_dim=[512, 256], act=nn.Tanh())
        self.concatMLP = MLP(hidden_dim=[512, 512], act=nn.Tanh())
        
        self.attn_weight = None
        
        self.attn_feat = DynamicAttention(input_dim=512, num_heads=144)
        self.attn_attn = DynamicAttention(input_dim=512, num_heads=1)
        # self.mask = torch.nn.Parameter(torch.ones(144))  # 初始化为全1
        # self.mask = F.softmax(self.mask)
        
        self.mask = MaskModule(num_heads=144).to(self.device)
        self.mask_global = MaskModule(num_heads=2)
        self.hard_mask = None
        
    # def mixup_data(self, x_I, x_T, alpha=1.0, use_cuda=True):
    #     '''Returns mixed inputs, pairs of targets, and lambda'''
    #     if alpha > 0:
    #         lam = np.random.beta(alpha, alpha)
    #     else:
    #         lam = 1

    #     batch_size = x_I.size()[0]
    #     if use_cuda:
    #         index = torch.randperm(batch_size).cuda()
    #     else:
    #         index = torch.randperm(batch_size)

    #     mixed_x_I = lam * x_I + (1 - lam) * x_I[index, :]
    #     mixed_x_T = lam * x_T + (1 - lam) * x_T[index, :]
    #     return mixed_x_I, mixed_x_T, lam
    
    def mixup_data(self, x, alpha=1.0, use_cuda=True):
        '''Returns mixed inputs, pairs of targets, and lambda'''
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1

        batch_size = x.size()[0]
        if use_cuda:
            index = torch.randperm(batch_size).to(self.device)
        else:
            index = torch.randperm(batch_size)

        mixed_x = lam * x + (1 - lam) * x[index, :]
        return mixed_x
        
    def update_mask(self,):
        if self.hard_mask is not None:
            # self.mask = MaskModule(num_heads=int((torch.sum(self.hard_mask)+1).item())).cuda()
            self.mask = MaskModule(num_heads=int((torch.sum(self.hard_mask)).item())).to(self.device)
        else:
            self.mask = MaskModule(num_heads=144).to(self.device)
            
    def freeze_hash_bn(self):
        self.hash[1].track_running_stats = False 
        self.restore_hash[1].track_running_stats = False
        for param in self.hash[1].parameters():
            param.requires_grad = False
        for param in self.restore_hash[1].parameters():
            param.requires_grad = False
        
    def unfreeze_hash_bn(self):
        self.hash[1].track_running_stats = True 
        self.restore_hash[1].track_running_stats = True
        for param in self.hash[1].parameters():
            param.requires_grad = True
        for param in self.restore_hash[1].parameters():
            param.requires_grad = True
    
    def forward(self, image_attn=None, image_feat=None, text_bow=None):  
        image_attn = F.normalize(image_attn, dim=-1)
        if self.training:
            image_attn_mixup = F.normalize(text_bow, dim=-1)
        
        if self.args.HARD_MASK == 'True':
            hard_mask_idx = torch.nonzero(self.hard_mask, as_tuple=False).flatten()
            # image_attn = torch.cat((image_attn[:,hard_mask_idx,:], torch.mean(image_attn * (1 - self.hard_mask).unsqueeze(0).unsqueeze(-1), dim=1, keepdim=True)), dim=1)
            image_attn = image_attn[:,hard_mask_idx,:]
            if self.training:
                image_attn_mixup = image_attn_mixup[:,hard_mask_idx,:]
            
        # b, s, c = image_attn.shape
        # image_attn = image_attn.view(-1, c)
        # image_attn = self.imgMLP(image_attn)
        # image_attn = image_attn.view(b, s, -1)

        # image_attn = image_attn.permute(1, 0, 2)
        # # text_embedding = text_embedding.permute(1, 0, 2) # [1, b, c]
        # transformer, attn_weight = self.TransformerEncoder(image_attn) # b, tag, img
        # transformer = transformer.permute(1, 0, 2)
        
        # # transformer = torch.mul(transformer, self.img_weight)
        # # tokens_image = torch.mean(transformer, dim=1)
        # tokens_image = torch.sum(transformer, dim=1)
        
        # attn_weights = self.attn_feat(image_feat)
        # attn_weights = attn_weights.unsqueeze(-1)
        
        # image_attn = image_attn.view(-1, c)
        # attn_weights = self.attn_attn(image_attn)
        # attn_weights = attn_weights.view(b, s, -1)
        # image_attn = image_attn.view(b, s, -1)
        
        # mask = F.softmax(self.mask)
        # mask = mask.unsqueeze(0).unsqueeze(-1)
        
        # tokens_image = torch.sum(image_attn * mask, dim=1)
        
        if self.training:
            # 随机mask指定比例的head
            probability = self.args.MASK_PROB
            # probability = 1
            mask = (torch.rand(image_attn.shape[1]) < probability).float().to(self.device)
            # mask = mask.unsqueeze(0).unsqueeze(-1)
            # image_attn_mask = image_attn * mask
            
            # 使用 (~mask.bool()) 来选择未被 mask 的位置
            no_mask = ~mask.bool()  # 未被 mask 的位置为 True
            mask = mask.unsqueeze(0).unsqueeze(-1)
            no_mask = no_mask.unsqueeze(0).unsqueeze(-1)
            
            # image_attn_nomask = image_attn * no_mask
            # image_attn_nomask_mean = image_attn_nomask.sum(dim=1, keepdim=True) / no_mask.sum(dim=1, keepdim=True).clamp(min=1)  # 避免除以 0
            # image_attn_nomask_mixup = self.mixup_data(image_attn_nomask)
            image_attn_mask = image_attn * mask + image_attn_mixup * no_mask
            
            image_attn_mask = self.mask(image_attn_mask)
            tokens_image_mask = torch.sum(image_attn_mask, dim=1)
            image_attn = self.mask(image_attn)
            tokens_image = torch.sum(image_attn, dim=1) 
            images = torch.cat([tokens_image, tokens_image_mask], dim=0)
            
        else:
            # probability = self.args.MASK_PROB
            # # probability = 1
            # mask = (torch.rand(image_attn.shape[1]) < probability).float().cuda()
            # # print(f'testing {mask}')
            # mask = mask.unsqueeze(0).unsqueeze(-1)
            # image_attn_mask = image_attn * mask
            
            image_attn = self.mask(image_attn)
            images = torch.sum(image_attn, dim=1) 
        
        # # 使用 (~mask.bool()) 来选择未被 mask 的位置
        # no_mask = ~mask.bool()  # 未被 mask 的位置为 True
        # image_attn_nomask = image_attn * no_mask
        # image_attn_nomask_mean = image_attn_nomask.sum(dim=1, keepdim=True) / no_mask.sum(dim=1, keepdim=True).clamp(min=1)  # 避免除以 0

        # # 替换被 mask 的位置为均值
        # image_attn = image_attn * no_mask + image_attn_nomask_mean * mask

        # image_attn = image_attn.permute(1, 0, 2)
        # image_attn_transformer, attn_weight = self.TransformerEncoder(image_attn)
        # image_attn = image_attn_transformer.permute(1, 0, 2)

        # tokens_image_mask = torch.mean(image_attn_mask, dim=1)
        # tokens_image = torch.mean(image_attn, dim=1)
        
        #-----------------------------------------------------------
        # if self.args.GLOBAL_CONCAT == 'True':
        #     if self.args.GLOBAL_CONCAT_Learned == 'True':
        #         tokens_image = tokens_image.unsqueeze(1)
        #         image_feat = image_feat.unsqueeze(1)
        #         tokens_image = torch.cat((tokens_image, image_feat), dim=1)
        #         tokens_image = self.mask_global(tokens_image)
        #         tokens_image = torch.sum(tokens_image, dim=1)
        #     else:
        #         tokens_image = 0.5*image_feat + 0.5*tokens_image
        # else:
        #     pass
        # tokens_image = torch.sum(image_feat, dim=1)
        
        # with torch.no_grad():
        #     self.freeze_hash_bn()
        #     img_hash_mask = self.hash(tokens_image_mask) # 1
        #     img_hash_tokens_mask = torch.tanh(img_hash_mask*self.alpha)
        #     img_attn_restore_mask = self.restore_hash(img_hash_mask)
        #     self.unfreeze_hash_bn() 
        
        # img_hash = self.hash(tokens_image)
        # img_hash_tokens = torch.tanh(img_hash*self.alpha)
        # img_attn_restore = self.restore_hash(img_hash)

        # img_hash_mask = self.hash(tokens_image_mask) # 1
        # img_hash_tokens_mask = torch.tanh(img_hash_mask*self.alpha)
        # img_attn_restore_mask = self.restore_hash(img_hash_mask)
        
        imgs_hash = self.hash(images) # 1
        imgs_hash_tokens = torch.tanh(imgs_hash*self.alpha)
        imgs_attn_restore = self.restore_hash(imgs_hash_tokens)

        # images = torch.cat((tokens_image, tokens_image_mask), dim=0) 
        # imgs_hash = self.hash(images) # 1
        # imgs_hash_tokens= torch.tanh(imgs_hash*self.alpha)
        # images_attn_restore = self.restore_hash(imgs_hash)
        
        # return img_hash_tokens, img_attn_restore, img_hash_tokens_mask, img_attn_restore_mask
        # return img_hash_tokens, img_attn_restore, img_hash_tokens_mask, img_attn_restore_mask
        return imgs_hash_tokens, imgs_attn_restore, None, None    
        # return imgs_hash_tokens[:image_attn.shape[0]], images_attn_restore[:image_attn.shape[0]], imgs_hash_tokens[image_attn.shape[0]:], images_attn_restore[image_attn.shape[0]:]
        # return img_hash_tokens, None
    
    def set_alpha(self, epoch):
        self.alpha = math.pow((1.0 * epoch + 1.0), 0.5)
        
    def load_word_embedding(self):
        config = read_yaml('config/common_config.yaml')
        file_path = Path(config['paths']['word_embedding_root']) / self.args.DATASET_NAME / f'{self.args.DATASET_NAME}_tags_feat.pkl'
        with open(file_path, 'rb') as file:
            return pickle.load(file)
    
    
class TxtNet(nn.Module):
    def __init__(self, args):
        super(TxtNet, self).__init__()
        self.args = args
        self.device = torch.device(getattr(args, 'device', 'cuda'))
        self.code_len = args.CODE_LEN
        self.common_dim = 512
        
        self.num_layer = self.args.NUM_LAYER
        self.nhead = self.args.NHEAD
        self.dropout = self.args.DROPOUT
        self.act = self.args.ACT
        crossEncoderLayer = TransformerEncoderLayerwithAttn(d_model=self.common_dim,
                                                    nhead=self.nhead,
                                                    dim_feedforward=self.common_dim,
                                                    activation=self.act,
                                                    dropout=self.dropout)
        crossEncoderNorm = nn.LayerNorm(normalized_shape=self.common_dim)
        self.TransformerEncoder = TransformerEncoderwithAttn(encoder_layer=crossEncoderLayer, num_layers=self.num_layer, norm=crossEncoderNorm)
        
        self.hash = nn.Sequential(
            nn.Linear(self.common_dim, self.common_dim*2),
            nn.BatchNorm1d(self.common_dim*2),
            nn.ReLU(),
            nn.Linear(self.common_dim*2, self.code_len),
        )  
        
        self.restore_hash = nn.Sequential(
            nn.Linear(self.code_len, self.common_dim*2),
            nn.BatchNorm1d(self.common_dim*2),
            nn.ReLU(),
            nn.Linear(self.common_dim*2, 512),
        ) 
        
        # self.hash = nn.Sequential(
        #     nn.BatchNorm1d(self.common_dim),
        #     nn.ReLU(),
        #     nn.Linear(self.common_dim, self.code_len),
        # )  
        
        # self.restore_hash = nn.Sequential(
        #     nn.BatchNorm1d(self.code_len),
        #     nn.ReLU(),
        #     nn.Linear(self.code_len, self.common_dim),
        # )  
        
        self.txtMLP = MLP(hidden_dim=[512, 256], act=nn.Tanh())
        # GZSL入口跳过未参与前向计算的标签词向量加载。
        if not getattr(args, 'GZSL', False):
            self.word_embedding = nn.Parameter(torch.as_tensor(self.load_word_embedding(), dtype=torch.float32)).to(self.device)
        self.attn_feat = DynamicAttention(input_dim=512, num_heads=96)
        self.attn_attn = DynamicAttention(input_dim=512, num_heads=1)
        # self.mask = torch.nn.Parameter(torch.ones(96))  # 初始化为全1
        self.mask = MaskModule(num_heads=96).to(self.device)
        self.mask_global = MaskModule(num_heads=2)
        self.hard_mask = None
        
    def mixup_data(self, x, alpha=1.0, use_cuda=True):
        '''Returns mixed inputs, pairs of targets, and lambda'''
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1

        batch_size = x.size()[0]
        if use_cuda:
            index = torch.randperm(batch_size).to(self.device)
        else:
            index = torch.randperm(batch_size)

        mixed_x = lam * x + (1 - lam) * x[index, :]
        return mixed_x
        
    def update_mask(self,):
        if self.hard_mask is not None:
            # self.mask = MaskModule(num_heads=int((torch.sum(self.hard_mask)+1).item())).cuda()
            self.mask = MaskModule(num_heads=int((torch.sum(self.hard_mask)).item())).to(self.device)
        else:
            self.mask = MaskModule(num_heads=96).to(self.device)
            
    def freeze_hash_bn(self):
        self.hash[1].track_running_stats = False 
        self.restore_hash[1].track_running_stats = False
        for param in self.hash[1].parameters():
            param.requires_grad = False
        for param in self.restore_hash[1].parameters():
            param.requires_grad = False
        
    def unfreeze_hash_bn(self):
        self.hash[1].track_running_stats = True 
        self.restore_hash[1].track_running_stats = True
        for param in self.hash[1].parameters():
            param.requires_grad = True
        for param in self.restore_hash[1].parameters():
            param.requires_grad = True
        
    def set_alpha(self, epoch):
        self.alpha = math.pow((1.0 * epoch + 1.0), 0.5)
    def forward(self, text_attn=None, text_feat=None, text_bow=None):
        # text_bow = text_bow.unsqueeze(-1)
        # text_embedding = text_bow * self.word_embedding
        # text_bow_nozero = text_bow.squeeze().sum(dim=-1, keepdim=True)
        
        # text_embedding = torch.sum(text_embedding, dim=1)
        # text_embedding = text_embedding / text_bow_nozero
        
        text_attn = F.normalize(text_attn, dim=-1)
        if self.training:
            text_attn_mixup = F.normalize(text_bow, dim=-1)
        
        
        if self.args.HARD_MASK == 'True':
            hard_mask_idx = torch.nonzero(self.hard_mask, as_tuple=False).flatten()
            # image_attn = torch.cat((image_attn[:,hard_mask_idx,:], torch.mean(image_attn * (1 - self.hard_mask).unsqueeze(0).unsqueeze(-1), dim=1, keepdim=True)), dim=1)
            text_attn = text_attn[:,hard_mask_idx,:]
            if self.training:
                text_attn_mixup = text_attn_mixup[:,hard_mask_idx,:]
        
        # attn_weights = self.attn_feat(text_feat)
        # attn_weights = attn_weights.unsqueeze(-1)

        # attn_weights = self.attn_attn(text_attn)
        # attn_weights = attn_weights.view(b, s, -1)
        
        # b, s, c = text_attn.shape
        # text_attn = text_attn.view(-1, c)
        # text_attn = self.txtMLP(text_attn)
        # text_attn = text_attn.view(b, s, -1)
        
        # tokens_text = torch.sum(text_attn * attn_weights, dim=1)
        
        # mask = F.softmax(self.mask, dim=0)
        # mask = mask.unsqueeze(0).unsqueeze(-1)
        
        # tokens_text = torch.sum(text_attn * mask, dim=1)
        
        if self.training:
            # 随机mask指定比例的head
            probability = self.args.MASK_PROB
            # probability = 1
            mask = (torch.rand(text_attn.shape[1]) < probability).float().to(self.device)
            # mask = mask.unsqueeze(0).unsqueeze(-1)
            # text_attn_mask = text_attn * mask
            
            no_mask = ~mask.bool()  # 未被 mask 的位置为 True
            mask = mask.unsqueeze(0).unsqueeze(-1)
            no_mask = no_mask.unsqueeze(0).unsqueeze(-1)
            
            # text_attn_nomask = text_attn * no_mask
            # text_attn_nomask_mean = text_attn_nomask.sum(dim=1, keepdim=True) / no_mask.sum(dim=1, keepdim=True).clamp(min=1)  # 避免除以 0
            # text_attn_nomask_mixup = self.mixup_data(text_attn_nomask)
            text_attn_mask = text_attn * mask + text_attn_mixup * no_mask
            
            # image_attn_mask = self.mask(image_attn_mask)
            # tokens_image_mask = torch.sum(image_attn_mask, dim=1)
            # image_attn = self.mask(image_attn)
            # tokens_image = torch.sum(image_attn, dim=1) 
            # images = torch.cat([tokens_image, tokens_image_mask], dim=0)
            
            text_attn_mask = self.mask(text_attn_mask)
            tokens_text_mask = torch.sum(text_attn_mask, dim=1)
            text_attn = self.mask(text_attn)
            tokens_text = torch.sum(text_attn, dim=1)
            texts = torch.cat([tokens_text, tokens_text_mask], dim=0)
            
        else:
            # probability = self.args.MASK_PROB
            # # probability = 1
            # mask = (torch.rand(text_attn.shape[1]) < probability).float().cuda()
            # mask = mask.unsqueeze(0).unsqueeze(-1)
            # text_attn_mask = text_attn * mask
            
            text_attn = self.mask(text_attn)
            texts = torch.sum(text_attn, dim=1) 
        
        # # 使用 (~mask.bool()) 来选择未被 mask 的位置
        # no_mask = ~mask.bool()  # 未被 mask 的位置为 True
        # text_attn_nomask = text_attn * no_mask
        # text_attn_nomask_mean = text_attn_nomask.sum(dim=1, keepdim=True) / no_mask.sum(dim=1, keepdim=True).clamp(min=1)  # 避免除以 0

        # # 替换被 mask 的位置为均值
        # text_attn = text_attn * no_mask + text_attn_nomask_mean * mask
        
        # text_attn = text_attn.permute(1, 0, 2)
        # text_attn_transformer, attn_weight = self.TransformerEncoder(text_attn)
        # text_attn = text_attn_transformer.permute(1, 0, 2)
        
        
        # text_attn_mask = self.mask(text_attn_mask)
        # tokens_text_mask = torch.sum(text_attn_mask, dim=1)
        # text_attn = self.mask(text_attn)
        # tokens_text = torch.sum(text_attn, dim=1)
        
        # tokens_text_mask = torch.sum(text_attn_mask, dim=1)
        # tokens_text = torch.sum(text_attn, dim=1)
        
        
        if self.args.GLOBAL_CONCAT == 'True':
            if self.args.GLOBAL_CONCAT_Learned == 'True':
                tokens_text = tokens_text.unsqueeze(1)
                text_feat = text_feat.unsqueeze(1)
                tokens_text = torch.cat((tokens_text, text_feat), dim=1)
                tokens_text = self.mask_global(tokens_text)
                tokens_text = torch.sum(tokens_text, dim=1)
            else:
                tokens_text = 0.5*text_feat + 0.5*tokens_text
        else:
            pass
        
        # tokens_text = torch.sum(text_attn, dim=1)
 
        # with torch.no_grad():
        #     self.hash[1].track_running_stats = False 
        #     self.restore_hash[1].track_running_stats = False
        #     txt_hash_mask = self.hash(tokens_text_mask)
        #     txt_hash_tokens_mask = torch.tanh(txt_hash_mask*self.alpha)
        #     text_attn_restore_mask = self.restore_hash(txt_hash_mask)
        #     self.hash[1].track_running_stats = True 
        #     self.restore_hash[1].track_running_stats = True
        
        # with torch.no_grad():
        #     self.freeze_hash_bn()
        #     txt_hash_mask = self.hash(tokens_text_mask)
        #     txt_hash_tokens_mask = torch.tanh(txt_hash_mask*self.alpha)
        #     text_attn_restore_mask = self.restore_hash(txt_hash_mask)
        #     self.unfreeze_hash_bn()
        
        # txt_hash = self.hash(tokens_text)
        # txt_hash_tokens = torch.tanh(txt_hash*self.alpha)
        # text_attn_restore = self.restore_hash(txt_hash)
        
        txts_hash= self.hash(texts)
        txts_hash_tokens = torch.tanh(txts_hash*self.alpha)
        txts_attn_restore = self.restore_hash(txts_hash_tokens)
        
        # txts = torch.cat((tokens_text, tokens_text_mask), dim=0) 
        # txts_hash = self.hash(txts) # 1
        # txts_hash_tokens= torch.tanh(txts_hash*self.alpha)
        # txts_attn_restore = self.restore_hash(txts_hash)
        
        # return txt_hash_tokens, text_attn_restore, txt_hash_tokens_mask, text_attn_restore_mask
        return txts_hash_tokens, txts_attn_restore, None, None
        # return txts_hash_tokens[:text_attn.shape[0]], txts_attn_restore[:text_attn.shape[0]], txts_hash_tokens[text_attn.shape[0]:], txts_attn_restore[text_attn.shape[0]:]
        # return txt_hash_tokens, None
    
    def load_word_embedding(self):
        config = read_yaml('config/common_config.yaml')
        file_path = Path(config['paths']['word_embedding_root']) / self.args.DATASET_NAME / f'{self.args.DATASET_NAME}_tags_feat.pkl'
        with open(file_path, 'rb') as file:
            return pickle.load(file)




        
class ImgNet_org(nn.Module):
    def __init__(self, args=None, img_feat_len=512):
        super(ImgNet_org, self).__init__()
        # self.code_len = args.CODE_LEN
        self.code_len = 12
        self.common_dim = 512
        self.alpha = 1.0
        self.hash = nn.Sequential(
            nn.Linear(self.common_dim, self.common_dim*2),
            nn.BatchNorm1d(self.common_dim*2),
            # nn.Tanh(),
            nn.ReLU(),
            nn.Linear(self.common_dim*2, self.code_len),
            # nn.Tanh()
        )  
    def set_alpha(self, epoch):
        self.alpha = math.pow((1.0 * epoch + 1.0), 0.5)
    def forward(self, x):
        # x = torch.sum(x, dim=1)
        x = F.normalize(x, dim=-1)
        image_hash = self.hash(x)
        image_hash = torch.tanh(image_hash*self.alpha)
        return image_hash


class TxtNet_org (nn.Module):
    def __init__(self, args):
        super(TxtNet_org, self).__init__()
        self.code_len = args.CODE_LEN
        self.common_dim = 512
        self.hash = nn.Sequential(
            nn.Linear(self.common_dim, self.common_dim*2),
            nn.BatchNorm1d(self.common_dim*2),
            # nn.Tanh(),
            nn.ReLU(),
            nn.Linear(self.common_dim*2, self.code_len),
            # nn.Tanh()
        )  
    def set_alpha(self, epoch):
        self.alpha = math.pow((1.0 * epoch + 1.0), 0.5)
    def forward(self, x):
        # x = torch.sum(x, dim=1)
        x = F.normalize(x, dim=-1)
        text_hash = self.hash(x)
        text_hash = torch.tanh(text_hash*self.alpha)
        return text_hash

if __name__ == '__main__':
    image_attn = torch.randn(2, 48, 512)
    prompt = torch.randn(48, 512)
    text_feat = torch.randn(2, 512)
    # model = MultiNet()
    # multi_hash = model(image_attn, prompt, text_feat)
    # print(multi_hash.shape)
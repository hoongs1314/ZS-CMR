from torch.utils.data import Dataset
import torch
import os
import numpy as np

class FolderDataset(Dataset):
    def __init__(self, folder_file_path):
        """
        初始化 Dataset 类，读取文件夹中的所有.npy文件。
        
        :param folder_path: 存放.npy文件的文件夹路径
        """
        # 获取文件夹下所有以 .npy 结尾的文件
        self.files = folder_file_path

    def __len__(self):
        """
        返回数据集的大小，即文件的数量。
        """
        return len(self.files)

    def __getitem__(self, index):
        """
        根据索引读取对应的.npy文件,并返回数据。
        
        :param index: 索引
        :return: 数据(numpy 数组）
        """
        # 获取对应的文件名
        file_path = self.files[index]
        # file_path = os.path.join(self.folder_path, file_name)
        
        # 读取 .npy 文件
        data = np.load(file_path, allow_pickle=True).item()
        
        # image_attn = torch.as_tensor(data['image_attn']).squeeze(0)
        # image_feat = torch.as_tensor(data['image_feat']).squeeze(0)
        # text_attn = torch.as_tensor(data['text_attn']).squeeze(0)
        # text_feat = torch.as_tensor(data['text_feat']).squeeze(0)
        
        image_attn = torch.from_numpy(data['image_attn']).view(-1,512)
        image_feat = torch.from_numpy(data['image_feat']).squeeze(0)
        text_attn = torch.from_numpy(data['text_attn']).view(-1,512)
        text_feat = torch.from_numpy(data['text_feat']).squeeze(0)
        label = torch.from_numpy(data['label']).float().squeeze(0)
        return image_attn, text_attn, image_feat, text_feat, label, index

class CustomDataSet(Dataset):
    def __init__(self, images, texts, labels):
        self.images = images
        self.texts = texts
        self.labels = labels

    def __getitem__(self, index):
        img = self.images[index]
        text = self.texts[index]
        label = self.labels[index]
        return img, text, label, index

    def __len__(self):
        count = len(self.images)
        assert len(self.images) == len(self.texts) == len(self.labels)
        return count

class OverallDataSet(Dataset):
    def __init__(self, images_attn, texts_attn, images_feat, texts_feat, labels):
        self.images_attn = images_attn
        self.texts_attn = texts_attn
        self.images_feat = images_feat
        self.texts_feat = texts_feat
        self.labels = labels

    def __getitem__(self, index):
        img_attn = self.images_attn[index]
        text_attn = self.texts_attn[index]
        img_feat = self.images_feat[index]
        text_feat = self.texts_feat[index]
        label = self.labels[index]
        return img_attn, text_attn, img_feat, text_feat, label, index

    def __len__(self):
        count = len(self.labels)
        assert len(self.images_attn) == len(self.texts_attn) == len(self.images_feat) == len(self.texts_feat) == len(self.labels)
        return count
    
class OverallDataSet_bow(Dataset):
    def __init__(self, images_attn, texts_attn, images_feat, texts_feat, texts_bow, labels):
        self.images_attn = images_attn
        self.texts_attn = texts_attn
        self.images_feat = images_feat
        self.texts_feat = texts_feat
        self.texts_bow = texts_bow
        self.labels = labels

    def __getitem__(self, index):
        img_attn = self.images_attn[index]
        text_attn = self.texts_attn[index]
        img_feat = self.images_feat[index]
        text_feat = self.texts_feat[index]
        texts_bow = self.texts_bow[index]
        label = self.labels[index]
        return img_attn, text_attn, img_feat, text_feat, texts_bow, label, index

    def __len__(self):
        count = len(self.labels)
        assert len(self.images_attn) == len(self.texts_attn) == len(self.images_feat) == len(self.texts_feat) == len(self.texts_bow) == len(self.labels)
        return count
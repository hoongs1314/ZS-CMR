import os
from pathlib import Path
import numpy as np
import pickle
import yaml
import torch
import re

def read_yaml(file_path):
    # 优先使用机器本地配置；未配置时读取仓库中的相对路径示例。
    config_path = Path(__file__).resolve().parents[1] / file_path
    local_path = config_path.with_name(config_path.stem + '.local.yaml')
    example_path = config_path.with_name(config_path.stem + '.example.yaml')
    config_path = local_path if local_path.is_file() else example_path
    with config_path.open('r', encoding='utf-8') as file:
        return yaml.safe_load(file)


def load_pickle(file_path):
    with open(file_path, 'rb') as file:
        return pickle.load(file)

def save_pickle(data, file_path):
    with open(file_path, 'wb') as file:
        pickle.dump(data, file)        
        
def load_dataset_path(dataset_name:str = 'MIRFlickr'):
    common_config = read_yaml('config/common_config.yaml') 
    root = common_config['paths']['raw_dataset_root']
    file_path = os.path.join(root, dataset_name, 'instance')
    file_name = sorted(os.listdir(file_path))
    file_paths = [os.path.join(file_path, file) for file in file_name]
    return file_paths

def load_split_index(dataset_name:str = 'MIRFlickr', folder_num:int = 3, folder_type:str = 'train'):
    common_config = read_yaml('config/common_config.yaml') 
    root = common_config['paths']['split_index_root']
    file_path = os.path.join(root, f'{dataset_name}_folders_{folder_num}_{folder_type}.pkl')
    split_index = load_pickle(file_path)
    return split_index


def load_dataset_bow(dataset_name:str = 'MIRFlickr', file_type:str = 'feature', data_type:str = 'train', modal:str = None):
    common_config = read_yaml('config/common_config.yaml')
    root = common_config['paths']['raw_dataset_root']
    file_path = os.path.join(root, dataset_name, 'instance')
    file_name = sorted(os.listdir(file_path))
    file_paths = [os.path.join(file_path, file) for file in file_name]
    return file_paths


def load_dataset(dataset_name:str = 'MIRFlickr', file_type:str = 'feature', data_type:str = 'train', modal:str = None):
    common_config = read_yaml('config/common_config.yaml')
    valid_dataset_name = ['MIRFlickr', 'NUSWIDE', 'MSCOCO']
    valid_file_types = ['feature', 'mlp', 'cls_attn', 'attn']
    valid_data_types = ['train', 'test', 'database', 'val']

    if dataset_name not in valid_dataset_name:
        raise ValueError(f"Invalid dataset_name. Expected one of {valid_dataset_name}.")
    if file_type not in valid_file_types:
        raise ValueError(f"Invalid file_type. Expected one of {valid_file_types}.")
    if data_type not in valid_data_types:
        raise ValueError(f"Invalid data_type. Expected one of {valid_data_types}.")
    
    path_img = os.path.join(common_config[dataset_name]['root'], data_type.capitalize(), common_config[dataset_name]['image'][file_type])
    path_txt = os.path.join(common_config[dataset_name]['root'], data_type.capitalize(), common_config[dataset_name]['text'][file_type])
    path_label = os.path.join(common_config[dataset_name]['root'], data_type.capitalize(), common_config[dataset_name]['label'])
    
    if modal == 'img':
        data_img = torch.as_tensor(load_pickle(path_img), dtype=torch.float32)
        data_label = torch.as_tensor(load_pickle(path_label), dtype=torch.float32)
        return data_img, data_label
    elif modal == 'txt':
        data_txt = torch.as_tensor(load_pickle(path_txt), dtype=torch.float32)
        data_label = torch.as_tensor(load_pickle(path_label), dtype=torch.float32)
        return data_txt, data_label
    else:
        data_img = torch.as_tensor(load_pickle(path_img), dtype=torch.float32)
        data_txt = torch.as_tensor(load_pickle(path_txt), dtype=torch.float32)
        data_label = torch.as_tensor(load_pickle(path_label), dtype=torch.float32)
        return data_img, data_txt, data_label
    
    
def load_dataset_generalization(dataset_name:str = 'MIRFlickr', domain_type:str = 'source', file_type:str = 'feature', data_type:str = 'train', modal:str = None):
    common_config = read_yaml('config/common_config_generalization.yaml')
    valid_dataset_name = ['MIRFlickr', 'NUSWIDE', 'MSCOCO']
    valid_file_types = ['feature', 'mlp', 'cls_attn', 'attn']
    valid_data_types = ['train', 'test', 'database', 'val']
    valid_domain_types = ['source', 'target']

    if dataset_name not in valid_dataset_name:
        raise ValueError(f"Invalid dataset_name. Expected one of {valid_dataset_name}.")
    if file_type not in valid_file_types:
        raise ValueError(f"Invalid file_type. Expected one of {valid_file_types}.")
    if data_type not in valid_data_types:
        raise ValueError(f"Invalid data_type. Expected one of {valid_data_types}.")
    if domain_type not in valid_domain_types:
        raise ValueError(f"Invalid domain_type. Expected one of {valid_domain_types}.")
    
    path_img = os.path.join(common_config[dataset_name]['root'], domain_type.capitalize(), data_type.capitalize(), common_config[dataset_name][domain_type]['image'][file_type])
    path_txt = os.path.join(common_config[dataset_name]['root'], domain_type.capitalize(), data_type.capitalize(), common_config[dataset_name][domain_type]['text'][file_type])
    path_label = os.path.join(common_config[dataset_name]['root'], domain_type.capitalize(), data_type.capitalize(), common_config[dataset_name][domain_type]['label'])
    
    if modal == 'img':
        data_img = torch.as_tensor(load_pickle(path_img), dtype=torch.float32)
        data_label = torch.as_tensor(load_pickle(path_label), dtype=torch.float32)
        return data_img, data_label
    elif modal == 'txt':
        data_txt = torch.as_tensor(load_pickle(path_txt), dtype=torch.float32)
        data_label = torch.as_tensor(load_pickle(path_label), dtype=torch.float32)
        return data_txt, data_label
    else:
        data_img = torch.as_tensor(load_pickle(path_img), dtype=torch.float32)
        data_txt = torch.as_tensor(load_pickle(path_txt), dtype=torch.float32)
        data_label = torch.as_tensor(load_pickle(path_label), dtype=torch.float32)
        return data_img, data_txt, data_label

# 待定，database还没分 chunk
def load_dataset_generalization_chunk(dataset_name:str = 'MIRFlickr', domain_type:str = 'source', file_type:str = 'feature', data_type:str = 'train', modal:str = None):
    common_config = read_yaml('config/common_config_generalization.yaml')
    valid_dataset_name = ['MIRFlickr', 'NUSWIDE', 'MSCOCO']
    valid_file_types = ['feature', 'mlp', 'cls_attn', 'attn']
    valid_data_types = ['train', 'test', 'database', 'val']
    valid_domain_types = ['source', 'target']

    if dataset_name not in valid_dataset_name:
        raise ValueError(f"Invalid dataset_name. Expected one of {valid_dataset_name}.")
    if file_type not in valid_file_types:
        raise ValueError(f"Invalid file_type. Expected one of {valid_file_types}.")
    if data_type not in valid_data_types:
        raise ValueError(f"Invalid data_type. Expected one of {valid_data_types}.")
    if domain_type not in valid_domain_types:
        raise ValueError(f"Invalid domain_type. Expected one of {valid_domain_types}.")
    
    path_img = os.path.join(common_config[dataset_name]['root'], domain_type.capitalize(), data_type.capitalize(), common_config[dataset_name]['image'][file_type])
    path_txt = os.path.join(common_config[dataset_name]['root'], domain_type.capitalize(), data_type.capitalize(), common_config[dataset_name]['text'][file_type])
    path_label = os.path.join(common_config[dataset_name]['root'], domain_type.capitalize(), data_type.capitalize(), common_config[dataset_name]['label'])
    
    if modal == 'img':
        data_img = torch.as_tensor(load_pickle(path_img), dtype=torch.float32)
        data_label = torch.as_tensor(load_pickle(path_label), dtype=torch.float32)
        return data_img, data_label
    elif modal == 'txt':
        data_txt = torch.as_tensor(load_pickle(path_txt), dtype=torch.float32)
        data_label = torch.as_tensor(load_pickle(path_label), dtype=torch.float32)
        return data_txt, data_label
    else:
        data_img = torch.as_tensor(load_pickle(path_img), dtype=torch.float32)
        data_txt = torch.as_tensor(load_pickle(path_txt), dtype=torch.float32)
        data_label = torch.as_tensor(load_pickle(path_label), dtype=torch.float32)
        return data_img, data_txt, data_label

def load_dataset_chunk(dataset_name:str = 'NUSWIDE', file_type:str = 'attn', data_type:str = 'database', chunk_name:str = 'chunk1', isLabel:bool = True):
    common_config = read_yaml('config/common_config.yaml')
    valid_dataset_name = ['MIRFlickr', 'NUSWIDE', 'MSCOCO']
    valid_file_types = ['feature', 'mlp', 'cls_attn', 'attn']
    valid_data_types = ['train', 'test', 'database']

    if dataset_name not in valid_dataset_name:
        raise ValueError(f"Invalid dataset_name. Expected one of {valid_dataset_name}.")
    if file_type not in valid_file_types:
        raise ValueError(f"Invalid file_type. Expected one of {valid_file_types}.")
    if data_type not in valid_data_types:
        raise ValueError(f"Invalid data_type. Expected one of {valid_data_types}.")
    
    path_img = os.path.join(common_config[dataset_name]['root'], data_type.capitalize(), common_config[dataset_name][chunk_name]['image'][file_type])
    path_txt = os.path.join(common_config[dataset_name]['root'], data_type.capitalize(), common_config[dataset_name][chunk_name]['text'][file_type])
    data_img = torch.as_tensor(load_pickle(path_img), dtype=torch.float32)
    data_txt = torch.as_tensor(load_pickle(path_txt), dtype=torch.float32)
    # data_label = torch.as_tensor(load_pickle(path_label), dtype=torch.float32)
    
    if isLabel:
        path_label = os.path.join(common_config[dataset_name]['root'], data_type.capitalize(), common_config[dataset_name]['label'])

        if dataset_name == 'MIRFlickr':
            data_label = torch.as_tensor(load_pickle(path_label), dtype=torch.float32)
        if dataset_name == 'NUSWIDE' or dataset_name == 'MSCOCO':
            match = re.search(r'\d+$', chunk_name)
            last_digit = match.group(0)
            data_label = torch.as_tensor(load_pickle(path_label), dtype=torch.float32)[int(last_digit):int(last_digit)+len(data_img)]
        return data_img, data_txt, data_label
    else:
        return data_img, data_txt
    
def load_dataset_filepath(dataset_name:str = 'NUSWIDE', file_type:str = 'image'):
    common_config = read_yaml('config/common_config.yaml')
    folder_path = os.path.join(common_config['paths']['raw_dataset_root'], dataset_name, 'image')
    files = [f for f in os.listdir(folder_path) if f.endswith('.npy')]
    pass
    
if __name__ == '__main__':
    # config = read_yaml('config/common_config.yaml')
    # print(config)
    # pass
    
    # data_feat_img_train, data_feat_txt_train, data_label_train = load_dataset('MIRFlickr', 'feature', 'train')
    # print(data_feat_img_train.shape, data_feat_txt_train.shape, data_label_train.shape)
    
    # import re
    
    # s = "chunk01"

    # # 使用正则表达式匹配字符串末尾的数字
    # match = re.search(r'\d+$', s)
    
    # last_digit = match.group(0)
    
    # print(type(last_digit))
    
    a = np.array([1,2,3,4,5])
    print(a[1:3])
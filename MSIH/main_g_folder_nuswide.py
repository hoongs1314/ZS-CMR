import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '3'
import re
import argparse
import scipy.io as sio
from transformers import set_seed
import importlib
import torch

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs", type=str)
    parser.add_argument("--SEED", default=2024, type=int)
    parser.add_argument("--ROOT", default='', type=str)
    parser.add_argument("--SHUFFLE", default=True, type=bool)
    parser.add_argument("--EVAL_INTERVAL", default=1, type=int)
    parser.add_argument("--OUTPUT_PATH", default='', type=str)
    parser.add_argument("--MODEL_CKPT_PATH", default='', type=str)
    
    parser.add_argument("--DATASET_NAME", default='NUSWIDE', type=str, help='MIRFlickr, NUSWIDE, MSCOCO')
    parser.add_argument("--FILE_TYPE", default='attn', type=str, help='attn, cls_attn, feature, mlp')
    parser.add_argument("--BATCH_SIZE_TRAIN", default=128, type=int, help='128, 256, 512') # flickr 128
    parser.add_argument("--BATCH_SIZE_TEST", default=2048, type=int, help='')
    parser.add_argument("--NUM_WORKERS", default=1, type=int, help='')
    
    parser.add_argument("--NUM_LAYER", default=1, type=int, help='1')
    parser.add_argument("--NHEAD", default=1, type=int, help='4, 8')
    parser.add_argument("--DROPOUT", default=0.5, type=float, help='0.1, 0.5')
    parser.add_argument("--ACT", default='gelu', type=str, help='gelu, relu')
    
    parser.add_argument("--IMG_HIDDEN_DIM", default=[512, 256], type=list, help='')
    parser.add_argument("--TXT_HIDDEN_DIM", default=[512, 256], type=list, help='')
    
    # parser.add_argument("--IMG_HIDDEN_DIM", default=[512, 4096, 256], type=list, help='')
    # parser.add_argument("--TXT_HIDDEN_DIM", default=[512, 4096, 256], type=list, help='')
    
    parser.add_argument("--MODEL_NAME", default='', type=str, help='')
    parser.add_argument("--CODE_LEN", default=128, type=int, help='16, 32, 64, 128')
    parser.add_argument("--EPOCHS_TOTAL", default=2, type=int, help='100')
    
    parser.add_argument("--EPOCHS_SELECT", default=10, type=int, help='10') # 
    
    parser.add_argument("--EPOCHS", default=10, type=int, help='100')
    parser.add_argument("--TEMPERATURE", default=0.5, type=float, help='Flickr 0.3, NUSWIDE 0.5/0.3, MSCOCO 0.3')
    parser.add_argument("--LR", default=1e-3, type=float, help='Flickr 1e-3, NUSWIDE 1e-4, MSCOCO 1e-3')
    parser.add_argument("--WD", default=1e-5, type=float, help='')
    
    parser.add_argument("--SCORES", default=70, type=float, help='55')
    parser.add_argument("--Trainer_Type", default='Trainer_g_folder', type=str, help='')
    parser.add_argument("--SCORES_Type", default='Partial', type=str, help='Total, Partial')
    parser.add_argument("--RATIO", default=0.4, type=float, help='')
    
    parser.add_argument("--MAP_Topk", default=50, type=int, help='50')
    parser.add_argument("--SMAP_Topk", default=50, type=int, help='50')
    parser.add_argument("--Recall_Topk_Ratio", default=0.125, type=float, help='') 
    
    parser.add_argument("--RESULT_SAVE_PATH", default='/data/wbw/TCMH_97/results/ablation/sp', type=str, help='') 
    parser.add_argument("--GLOBAL_CONCAT", default='False', type=str, help='') 
    parser.add_argument("--GLOBAL_CONCAT_Learned", default='False', type=str, help='')
    parser.add_argument("--HARD_MASK", default='True', type=str, help='')
    
    parser.add_argument("--a1", default=0.01, type=float, help='')
    parser.add_argument("--lambda1", default=1, type=float, help='0.01, 1, 1')
    parser.add_argument("--lambda2", default=10, type=float, help='10')
    parser.add_argument("--lambda3", default=1, type=float, help='0.1, 1, 10/1')
    parser.add_argument("--hard_mask_threshold", default=0.7, type=float, help='0.7, 0.9, 0.1/0.2/0.3')
    
    parser.add_argument("--folder_num", default=3, type=int, help='')
    parser.add_argument("--folder_type", default='test', type=str, help='')
    parser.add_argument("--replacement_ratio", default=0.2, type=float, help='')
    
    parser.add_argument("--MASK_PROB", default=0.8, type=float, help='')
    parser.add_argument("--sparse_softmax_threshold", default=0.5, type=float, help='')
    
    # 参数敏感性分析（hard_mask_threshold; MASK_PROB; sparse_softmax_threshold; lambda1; lambda2; lambda3）
    
    
    # parser.add_argument("--Recall_Topk", default=1000, type=int, help='')
    args = parser.parse_args()
    print(args)
    return args

def main(args):
    set_seed(seed=2024)
    # logger, stream_log, txt_log = get_logger()
    if args.Trainer_Type == 'Trainer_g_folder':
        trainer = importlib.import_module('.trainer_g_folder', package='trainer')
        trainer = getattr(trainer, 'Trainer')(args)
    else:
        raise NotImplementedError
    
    trainer.train()
    pass

def get_args_parser():
    parser = argparse.ArgumentParser("Completeness part", add_help=False)

    # Model parameters
    parser.add_argument(
        "--model",
        default="ViT-B-16",
        type=str,
        metavar="MODEL",
        help="Name of model to use",
    )
    parser.add_argument(
        "--text_descriptions",
        # default="image_descriptions_general",
        default="google_3498_english",
        type=str,
        help="name of the evalauted text set",
    )
    parser.add_argument(
        "--text_outsummary",
        default="head_description_summary",
        type=str,
        help="The folder with the text files",
    )
    parser.add_argument(
        "--text_outscores",
        default="head_description_scores",
        type=str,
        help="The folder with the text files",
    )
    parser.add_argument(
        "--root", type=str, default="/data/WangBoWen/TCMH/text_span", help="project root"
    )
    parser.add_argument(
        "--dataset", type=str, default="MIRFlickr", help="MIRFlickr, NUSWIDE or MSCOCO"
        # "--dataset", type=str, default="MSCOCO", help="MIRFlickr, NUSWIDE or MSCOCO"
    )
    parser.add_argument(
        "--num_of_last_layers",
        type=int,
        default=4,
        help="How many attention layers to replace.",
    )
    parser.add_argument(
        "--texts_per_head",
        type=int,
        default=5,
        help="The number of text examples per head.",
    )
    parser.add_argument("--device", default="cuda:0", help="device to use for testing")
    return parser 

if __name__ == '__main__':

    args = parse_args()
    main(args)

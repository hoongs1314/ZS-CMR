set -e
for model in 'MSIH'
do
    for dataname in 'MSCOCO'
    do
        for bit in 8 16 32 64 128
        do
            CUDA_VISIBLE_DEVICES=2 python -u main_g_folder_coco.py --CODE_LEN $bit --DATASET_NAME $dataname --MODEL_NAME $model --Trainer_Type 'Trainer_g_folder' --RESULT_SAVE_PATH '/data/wbw/TCMH_97/results/generalization_folder_mask/' --HARD_MASK True --lambda1 1 --lambda2 10 --lambda3 1 --TEMPERATURE 0.3 --hard_mask_threshold 0.3 --EPOCHS_SELECT 100 --EVAL_INTERVAL 10 --folder_type 'test' --replacement_ratio 0.2 --MASK_PROB 0.2
        done
    done
done

#  'NUSWIDE' 'MSCOCO'
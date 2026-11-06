set -e
for model in 'MSIH'
do
    for dataname in 'NUSWIDE'
    do
        for bit in 8 16 32 64 128
        do
            CUDA_VISIBLE_DEVICES=0 python -u main_g_folder_nuswide.py --EPOCHS_SELECT 10 --EVAL_INTERVAL 1 --CODE_LEN $bit --DATASET_NAME $dataname --MODEL_NAME $model --Trainer_Type 'Trainer_g_folder' --RESULT_SAVE_PATH '/data/wbw/TCMH_97/results/generalization_folder_mask/' --HARD_MASK True --lambda1 1 --lambda2 10 --lambda3 1 --a1 0.01 --hard_mask_threshold 0.8 --TEMPERATURE 0.5 --LR 0.001 --folder_type 'test' --replacement_ratio 0.2 --MASK_PROB 0.2
        done
    done
done

#  'NUSWIDE' 'MSCOCO'
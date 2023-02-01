#!/bin/bash

while getopts i:o:m:g: flag
do
    case ${flag} in
        i) INPUT_FILE=${OPTARG};;
        o) OUTPUT_DIR=${OPTARG};;
        m) MODEL_NAME=${OPTARG};;
        g) INPUT_GOLD_FILE=${OPTARG};;
    esac
done

cd $SCRATCH/awesome-align

CUDA_VISIBLE_DEVICES=0 awesome-train \
    --output_dir=$OUTPUT_DIR \
    --model_name_or_path=$MODEL_NAME \
    --extraction 'softmax' \
    --do_train \
    --train_so \
    --train_data_file=$INPUT_FILE \
    --train_gold_file=$INPUT_GOLD_FILE \
    --per_gpu_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --num_train_epochs 5 \
    --learning_rate 1e-4 \
    --save_steps 200

echo "Files saved in $OUTPUT_DIR"
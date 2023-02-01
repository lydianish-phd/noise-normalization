#!/bin/bash

while getopts i:o:m: flag
do
    case ${flag} in
        i) INPUT_FILE=${OPTARG};;
        o) OUTPUT_FILE=${OPTARG};;
        m) MODEL_PATH=${OPTARG};;
    esac
done

cd $SCRATCH/awesome-align

echo "Generating awesome-align Pharaoh-style index alignment pairs..."

CUDA_VISIBLE_DEVICES=0 awesome-align \
    --output_file=$OUTPUT_FILE \
    --model_name_or_path=$MODEL_PATH \
    --data_file=$INPUT_FILE \
    --extraction 'softmax' \
    --batch_size 32


#!/bin/bash

while getopts c: flag
do
    case ${flag} in
        c) CONFIG_FILE_PATH=${OPTARG};;
    esac
done

python $HOME/noise-normalization/src/corrector/finetune-dlm.py $CONFIG_FILE_PATH
#python $HOME/noise-normalization/src/corrector/finetune-mlm.py $CONFIG_FILE_PATH
#python $HOME/noise-normalization/src/corrector/finetune-mlm-wwm.py $CONFIG_FILE_PATH
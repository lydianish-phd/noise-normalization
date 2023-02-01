#!/bin/bash

while getopts c: flag
do
    case ${flag} in
        c) CONFIG_FILE_PATH=${OPTARG};;
    esac
done

python $SCRIPTS/noise-normalization/src/corrector/finetune-mlm.py $CONFIG_FILE_PATH
#python $SCRIPTS/noise-normalization/src/corrector/finetune-mlm-wwm.py $CONFIG_FILE_PATH
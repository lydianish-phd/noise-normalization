#!/bin/bash

while getopts c: flag
do
    case ${flag} in
        c) CONFIG_FILE_PATH=${OPTARG};;
    esac
done

python $SCRIPTS/noise-normalization/src/detector/finetune-token-classif.py $CONFIG_FILE_PATH
import os, configargparse
from datasets import load_dataset
import utils

if __name__ == "__main__":
    parser = configargparse.ArgParser()
    parser.add("-c", "--config-file", dest="config_file", help="path to config file", type=str, is_config_file=True)
    parser.add("-i", "--input-file", dest="input_file", help="path to raw input file", type=str, default="/scratch/lnishimw/datasets/lexnorm2015/test/test.uncased.raw.src")
    parser.add("-o", "--output-dir", dest="output_dir", help="path to directory to save model outputs", type=str, default="/scratch/lnishimw/experiments/noise-normalization/detector/draft_experiment")
    parser.add("-m", "--model-path", dest="model_path", help="path to pretrained detector model", type=str, default="/scratch/lnishimw/experiments/noise-normalization/detector/experiment_010_bis/models")
    parser.add("-v", "--verbose", help="enable verbose mode (prints predictions in the terminal)", default=False, action="store_true")
    args = parser.parse_args()

    print("Loading dataset...")
    datasets = load_dataset('text', data_files={"sources": args.input_file})
    sources = datasets["sources"].rename_column("text", "input_sentence")
    
    print("Initializing model...")
    model = utils.Detector(args.model_path, args.verbose)
    print(model)

    print("Generating noise label predictions...")
    predictions = sources.map(lambda rows: model.detect_noise(rows))

    print("Saving dataset to disk...")
    os.makedirs(args.output_dir, exist_ok=True)
    predictions.save_to_disk(args.output_dir)

    print("Encoded dataset file saved in", args.output_dir)


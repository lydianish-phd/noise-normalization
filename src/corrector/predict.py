import os, configargparse
from datasets import load_from_disk
import utils
import torch

if __name__ == "__main__":
    parser = configargparse.ArgParser()
    parser.add("-c", "--config-file", dest="config_file", help="path to config file", type=str, is_config_file=True)
    parser.add("-i", "--input-file", dest="input_file", help="path to raw input file", type=str, default="/scratch/lnishimw/datasets/lexnorm2015/test/test.uncased.raw.src")
    parser.add("-d", "--input-dir", dest="input_dir", help="path to input dataset directory (saved from detection step)", type=str, default="/scratch/lnishimw/experiments/noise-normalization/detector/experiment_010_bis")
    parser.add("-o", "--output-dir", dest="output_dir", help="path to directory to save model outputs", type=str, default="/scratch/lnishimw/experiments/noise-normalization/corrector/draft_experiment")
    parser.add("-m", "--model-names", dest="model_names", help="space-separated list of names of correcormodels to use. Available models: " + str(utils.CORRECTOR_MODEL_NAMES), nargs="+", type=str, default=[ "BERT" ])
    parser.add("-k", "--topk", help="k number of top predictions to generate (default 5)", type=int, default=1)
    parser.add("-a", "--alphas", help="list of alpha parameters for adding edit distance scores to the model predictions (default 0.0), with --iterative, it's the list of alphas for each iteration", nargs="+", type=float, default=[ 0.0 ])
    parser.add("-v", "--verbose", help="enable verbose mode (prints predictions in the terminal)", default=False, action="store_true")
    parser.add("-l", "--aligned", help="the data is aligned (1-1, 1-n, n-1 normalization)", default=False, action="store_true")
    parser.add("-r", "--autoregressive", help="normalization to be done autoregressively", default=False, action="store_true")

    args = parser.parse_args()

    if torch.cuda.is_available() and torch.cuda.device_count() >= 1:
        print("Using GPU:", torch.cuda.get_device_name(torch.cuda.current_device()))

    print("Loading dataset...")
    dataset_path = os.path.join(args.input_dir, "predictions")
    dataset = load_from_disk(dataset_path)
    #dataset = dataset.select([0, 10, 20, 30, 40, 50]) # For testing

    print("Initializing corrector model...")
    corrector_model_name = utils.CorrectorModels[args.model_names[0]].value
    corrector = utils.Corrector(corrector_model_name, topk=args.topk, aligned=args.aligned, verbose=args.verbose)
    
    if args.autoregressive and corrector_model_name==utils.CorrectorModels["BART"].value: 
        print("Initializing detector model...")
        detector_model_path = os.path.join(args.input_dir, "models")
        detector = utils.Detector(detector_model_path, verbose=args.verbose)

        detector_corrector = utils.DetectorCorrector(detector, corrector)
        print(detector_corrector)

        print("Autoregressively generating predictions for masked tokens...")
        dataset = dataset.map(lambda rows: detector_corrector.normalize_noise(rows))
        dataset = dataset.map(lambda rows: detector_corrector.top_output_sentence(rows))

        print("Saving output sentences to file...")
        output_file_name = '.'.join([args.model_names[0]] + os.path.basename(args.input_file).split('.')[1:-2] + ["aligned.norm.json"] if args.aligned else ["raw.norm"])
        output_file_path = os.path.join(args.output_dir, output_file_name)
        utils.write_sentences(dataset, output_file_path, args.aligned)
        dataset.remove_columns(["scores", "output_sentences", "top_output_sentence"])
    else:
        print("Preprocessing: masking and tokenizing inputs...")
        dataset = dataset.map(lambda rows: corrector.mask_and_tokenize(rows))

        for alpha in args.alphas:  
            corrector.alpha = alpha
            print(corrector)

            print("Generating predictions for masked tokens...")
            dataset = dataset.map(lambda rows: corrector.normalize_noise(rows))

            print("Postprocessing: decoding outputs...")
            dataset = dataset.map(lambda rows: corrector.output_sentences(rows))
            dataset = dataset.map(lambda rows: corrector.top_output_sentence(rows))

            print("Saving output sentences to file...")
            output_dir = os.path.join(args.output_dir, "alpha_" + str(alpha))
            os.makedirs(output_dir, exist_ok=True)
            output_file_name = '.'.join([args.model_names[0]] + os.path.basename(args.input_file).split('.')[1:-2] + ["aligned.norm.json"] if args.aligned else ["raw.norm"])
            output_file_path = os.path.join(output_dir, output_file_name)
            utils.write_sentences(dataset, output_file_path, args.aligned)
            dataset.remove_columns(["predictions", "scores", "output_sentences", "top_output_sentence"])
        
    print("Files saved in", args.output_dir)


import os, argparse, json
import utils

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--ref", dest="reference_file", help="path to reference file (aligned indices)", type=str, default="/scratch/lnishimw/datasets/lexnorm2015/test/test.uncased.aligned.indices.src-ref")
    parser.add_argument("-p", "--pred", dest="prediction_file", help="path to prediction file (aligned indices)", type=str, default="/scratch/lnishimw/experiments/noise-normalization/alignments/draft_experiment/test.uncased.raw.indices.awesome.finetuned.src-ref")
    parser.add_argument("-o", "--output-dir", dest="output_dir", help="path to directory to save the index pairs alignment file", type=str, default="/scratch/lnishimw/experiments/noise-normalization/alignments/draft_experiment")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    output_filename_list = os.path.basename(args.prediction_file).split('.')
    output_file = os.path.join(args.output_dir, "alignment_scores." + '.'.join(output_filename_list[:-1]) + ".json")

    scores = {}
    scores["data_params"] = output_filename_list[1:-1]
    scores["metrics"] = { "aer": utils.aer(args.reference_file, args.prediction_file) }

    print("scores", scores)
    with open(output_file, 'w') as f:
        json.dump(scores, f)


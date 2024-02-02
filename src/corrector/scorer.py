import json, argparse, os
from fnmatch import fnmatch
import utils

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--source-file",help="path to source file", type=str, default="/scratch/lnishimw/datasets/lexnorm2015/test/test.uncased.raw.src")
    parser.add_argument("-r", "--reference-file", help="path to reference file", type=str, default="/scratch/lnishimw/datasets/lexnorm2015/test/test.uncased.raw.ref")
    parser.add_argument("-l", "--labels", help="path to gold noise labels file", type=str, default="/scratch/lnishimw/datasets/lexnorm2015/test/test.uncased.aligned.bin-labels.src.json")
    parser.add_argument("-o", "--output-dir", help="path to directory to save scores (where the prediction files are)", type=str, default="/scratch/lnishimw/experiments/noise-normalization/corrector/draft_experiment")
    parser.add_argument("-a", "--aligned", help="the data is aligned (1-1, 1-n, n-1 normalization)", default=False, action="store_true")
    parser.add_argument("-b", "--baseline", help="generate leave-as-is baseline scores", default=False, action="store_true")
    parser.add_argument("-c", "--corrector-only", help="there are no detector outputs", default=False, action="store_true")
    parser.add_argument("-m", "--metrics", help="space-separated list of metric names (sacrebleu, comet, ter, wer)", nargs="+", type=str, default=["sacrebleu", "comet"])

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.baseline:
        # baseline scores file
        prediction_file = args.source_file
        source_filename = os.path.basename(args.source_file)
        if args.aligned:
            baseline_filename = f"baseline.aligned.{source_filename}"
        else:
            baseline_filename = f"baseline.raw.{source_filename}.json"
        output_file = os.path.join(args.output_dir, baseline_filename)
        scores = {}
        scores["model_name"] = "LAI"
        scores["data_params"] = baseline_filename.split('.')[1:-1]
        scores["metrics"] = utils.scorer(args.source_file, args.reference_file, prediction_file, metrics=args.metrics, aligned=args.aligned, baseline=args.baseline)
        scores["stats"] = utils.stats(args.source_file, prediction_file, aligned=args.aligned, baseline=args.baseline)
        print("scores", scores)
        with open(output_file, 'w') as f:
            json.dump(scores, f)
        
        # reference stats file
        if args.aligned:
            reference_stats_filename = f"reference_stats.aligned.{source_filename}" 
            output_file = os.path.join(args.output_dir, reference_stats_filename)
            stats = {}
            stats["data_params"] = reference_stats_filename.split('.')[1:-1]
            stats["stats"] = utils.stats(args.source_file, args.reference_file, baseline=args.baseline)
            print("stats", stats)
            with open(output_file, 'w') as f:
                json.dump(stats, f)
    else:
        all_scores = []
        source_filename = os.path.basename(args.source_file)
        if args.aligned:
            output_file = os.path.join(args.output_dir, f"scores.aligned.{source_filename}")
            for filename in os.listdir(args.output_dir):
                if fnmatch(filename, "*.aligned.norm.json"):
                    prediction_file = os.path.join(args.output_dir, filename)
                    filename_split = filename.split('.')
                    scores = {}
                    scores["model_name"] = filename_split[0]
                    scores["data_params"] = filename_split[1:-2]
                    scores["metrics"] = utils.scorer(args.source_file, args.reference_file, prediction_file, metrics=args.metrics, aligned=args.aligned)
                    if not args.corrector_only:
                        scores["detector_metrics"] = utils.detector_metrics(args.gold_labels_file, prediction_file)
                    scores["stats"] = utils.stats(args.source_file, prediction_file, aligned=args.aligned)
                    all_scores.append(scores)
            print("scores", all_scores)
            with open(output_file, 'w') as f:
                json.dump(all_scores, f)
        else:
            output_file = os.path.join(args.output_dir, f"scores.raw.{source_filename}.json")
            for filename in os.listdir(args.output_dir):
                if fnmatch(filename, "*.raw.norm"):
                    prediction_file = os.path.join(args.output_dir, filename)
                    filename_split = filename.split('.')
                    scores = {}
                    scores["model_name"] = filename_split[0]
                    scores["data_params"] = filename_split[1:-1]
                    scores["metrics"] = utils.scorer(args.source_file, args.reference_file, prediction_file, metrics=args.metrics, aligned=args.aligned)
                    scores["stats"] = utils.stats(args.source_file, prediction_file, aligned=args.aligned)
                    all_scores.append(scores)
            print("scores", all_scores)
            with open(output_file, 'w') as f:
                json.dump(all_scores, f)

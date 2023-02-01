import argparse, os
import utils

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--src", dest="source_file", help="path to source file (aligned json or raw)", type=str, default="/scratch/lnishimw/datasets/lexnorm2015/test/test.uncased.raw.src")
    parser.add_argument("-p", "--pred", dest="prediction_file", help="path to prediction file (aligned json or raw)", type=str, default="/scratch/lnishimw/datasets/lexnorm2015/test/test.uncased.raw.ref")
    parser.add_argument("-o", "--output-dir", dest="output_dir", help="path to directory to save the index pairs alignment file", type=str, default="/scratch/lnishimw/experiments/noise-normalization/alignments/draft_experiment")
    parser.add_argument("-a", "--aligned", dest="aligned", help="the data is aligned (1-1, 1-n, n-1 normalization)", default=False, action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    source_filename_list = os.path.basename(args.source_file).split('.')
    prediction_filename_list = os.path.basename(args.prediction_file).split('.')
    
    if args.aligned:
        output_filename = '.'.join(prediction_filename_list[:-2]) + ".indices." + source_filename_list[-2] + '-' + prediction_filename_list[-2]
        
        print("Formatting data into Pharaoh-style index alignment pairs...")
        pairs = utils.index_alignments(args.source_file, args.prediction_file)
        
        print("Writing " + output_filename + " file...")
        pairs.to_csv(os.path.join(args.output_dir, output_filename), header=None, index=None)

    else:
        output_filename = '.'.join(prediction_filename_list[:-1]) + '.' + source_filename_list[-1] + '-' + prediction_filename_list[-1]
        output_file = os.path.join(args.output_dir, output_filename)
        
        print("Writing", output_filename, "file...")
        with open(args.source_file) as f1, open(args.prediction_file) as f2, open(os.path.join(args.output_dir, output_filename), "w") as f3:
            for (src, ref) in zip(f1, f2):
                f3.write(src.rstrip() + " ||| " + ref)
    print("Files saved in " + args.output_dir)
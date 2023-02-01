import argparse, os
import utils

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--src", dest="source_file", help="path to source file (aligned json)", type=str, default="/scratch/lnishimw/datasets/lexnorm2015/test/test.uncased.aligned.src.json")
    parser.add_argument("-r", "--ref", dest="reference_file", help="path to reference file (aligned json)", type=str, default="/scratch/lnishimw/datasets/lexnorm2015/test/test.uncased.aligned.ref.json")
    parser.add_argument("-o", "--output-dir", dest="output_dir", help="path to directory to save the annotated file", type=str, default="/scratch/lnishimw/experiments/noise-normalization/detector/draft_experiment")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    source_filename_list = os.path.basename(args.source_file).split('.')
    binary_output_filename = '.'.join(source_filename_list[:-2]) + ".bin-labels." + '.'.join(source_filename_list[-2:]) 
    multi_output_filename = '.'.join(source_filename_list[:-2]) + ".multi-labels." + '.'.join(source_filename_list[-2:]) 

    print("Annotating binary and multi-class token classification labels...")
    binary_labeled_data, multi_labeled_data = utils.noise_labels(args.source_file, args.reference_file)
    binary_labeled_data.to_json(r'' + os.path.join(args.output_dir, binary_output_filename), orient='records', lines=True)
    multi_labeled_data.to_json(r'' + os.path.join(args.output_dir, multi_output_filename), orient='records', lines=True)
    
    print("Files saved in " + args.output_dir)
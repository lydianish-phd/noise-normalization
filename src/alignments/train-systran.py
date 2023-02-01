import systran_align, argparse, os

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input-file", dest="input_file", help="path to paired raw input file (src ||| pred)", type=str, default="/scratch/lnishimw/datasets/lexnorm2015/train/train.uncased.raw.src-ref")
    parser.add_argument("-o", "--output-dir", dest="output_dir", help="path to directory to save the index pairs alignment file", type=str, default="/scratch/lnishimw/experiments/noise-normalization/alignments/draft_experiment")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    input_filename_list = os.path.basename(args.input_file).split('.')
    forward_probs_filename = '.'.join(input_filename_list[:-1]) + ".fw-probs.systran." + input_filename_list[-1]
    backward_probs_filename = '.'.join(input_filename_list[:-1]) + ".bw-probs.systran." + input_filename_list[-1]
    
    print("Generating forward and backward probabilities from the train data...")
    print("Writing", forward_probs_filename, "file...")
    print("Writing", backward_probs_filename, "file...")
    systran_align.generate_alignment_probabilities(args.input_file, os.path.join(args.output_dir, forward_probs_filename), os.path.join(args.output_dir, backward_probs_filename))
    print("Files saved in", args.output_dir)

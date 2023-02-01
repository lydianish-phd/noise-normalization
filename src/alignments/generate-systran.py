import systran_align
import os, argparse, json
import utils

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input-file", dest="input_file", help="path to paired raw input file (src ||| pred)", type=str, default="/scratch/lnishimw/datasets/lexnorm2015/test/test.uncased.raw.src-ref")
    parser.add_argument("-f", "--forward-probs-file", dest="forward_probs_file", help="path to forward probabilities file", type=str, default="/scratch/lnishimw/models/checkpoints/systran/train.uncased.raw.fw-probs.systran.src-ref")
    parser.add_argument("-b", "--backward-probs-file", dest="backward_probs_file", help="path to backward probabilities file", type=str, default="/scratch/lnishimw/models/checkpoints/systran/train.uncased.raw.bw-probs.systran.src-ref")
    parser.add_argument("-o", "--output-dir", dest="output_dir", help="path to directory to save the index pairs alignment file", type=str, default="/scratch/lnishimw/experiments/noise-normalization/alignments/draft_experiment")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    input_filename_list = os.path.basename(args.input_file).split('.')
    output_filename =  '.'.join(input_filename_list[:-1]) + ".indices.systran." + input_filename_list[-1]
    output_file = os.path.join(args.output_dir, output_filename)

    print("Generating systran Pharaoh-style index alignment pairs...")
    aligner = systran_align.Aligner(args.forward_probs_file, args.backward_probs_file)
    pairs = utils.index_alignments_systran(aligner, args.input_file)
    
    print("Writing " + output_filename + " file...")
    pairs.to_csv(output_file, header=None, index=None)

    print("Files saved in " + args.output_dir)
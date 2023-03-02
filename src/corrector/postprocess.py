import argparse, os
from fnmatch import fnmatch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output-dir", dest="output_dir", help="path to directory where the prediction files are", type=str, default="/scratch/lnishimw/experiments/noise-normalization/corrector/draft_experiment")
    parser.add_argument("-a", "--aligned", dest="aligned", help="the data is aligned (1-1, 1-n, n-1 normalization)", default=False, action="store_true")
    args = parser.parse_args()

    print("Working directory", args.output_dir)
    for filename in os.listdir(args.output_dir):
        if fnmatch(filename, "*.cased.raw.norm"):
            new_filename = '.'.join(filename.split('.')[:-3]) + ".uncased.raw.norm"
            print("Processing", new_filename)
            with open(os.path.join(args.output_dir, filename)) as f1, open(os.path.join(args.output_dir, new_filename), "w") as f2:
                while line := f1.readline():
                    f2.write(line.lower())
            
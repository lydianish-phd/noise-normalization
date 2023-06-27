import utils
import os, configargparse

if __name__ == "__main__":
    parser = configargparse.ArgParser()
    parser.add("-i", "--input-dir", dest="input_dir", help="path to directory to read error matrices", type=str, default="/home/lnishimw/scratch/experiments/noise-normalization/laser/experiment_023/results")
    parser.add("-o", "--output-dir", dest="output_dir", help="path to directory to save plots", type=str, default="/home/lnishimw/scratch/experiments/noise-normalization/laser/experiment_023/plots")
    parser.add("-p", "--pdf", help="save plots as pdf rather than png", default=False, action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("N-way heatmaps...")
    for lang_set in [ utils.MULTI_LANG_SET, utils.NOISY_LANG_SET ]:
        utils.xsim_nway_heatmap(lang_set, args.input_dir, args.output_dir, args.pdf)

    langs = utils.NOISY_LANGS
    #langs.remove("eng_leet_Latn")
    #langs.remove("eng_spac_Latn")

    print("2-way plots...")
    utils.xsim_2way_plot(langs, utils.MULTI_LANG_SET, args.input_dir, args.output_dir, args.pdf)

    print("Plots saved in", args.output_dir)
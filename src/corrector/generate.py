import os, sys, itertools, configargparse, multiprocessing, functools
from pprint import pprint
from datasets import load_dataset
import utils

if __name__ == "__main__":
    parser = configargparse.ArgParser()
    parser.add("sources", help="space-separated raw input sentences (each sentence in quotes)", nargs="*", type=str)
#    parser.add("-c", "--config-file", dest="config_file", help="path to config file", type=str, is_config_file=True, default="/home/lnishimw/scripts/noise-normalization/src/corrector/generate-config.yaml")
    parser.add("-i", "--input-file", dest="input_file", help="(Required if no sources given) path to raw input file", type=str, default="")
    parser.add("-o", "--output-dir", dest="output_dir", help="path to directory to save model outputs", type=str, default="/scratch/lnishimw/experiments/noise-normalization/corrector/draft_experiment")
    parser.add("-k", "--topk", help="k number of top predictions to generate (default 5)", type=int, default=5)
    parser.add("-a", "--alphas", help="list of alpha parameters for adding edit distance scores to the model predictions (default 0.0), with --iterative, it's the list of alphas for each iteration", nargs="+", type=float, default=[0.0])
    parser.add("-m", "--model-names", dest="model_names", help="space-separated list of names of models to use. Available models: " + str(utils.CORRECTOR_MODEL_NAMES), nargs="+", type=str, default=utils.CORRECTOR_MODEL_NAMES)
    parser.add("-p", "--plots", dest="plots", help="enable plotting figures", default=False, action="store_true")
    parser.add("-t", "--iterative", help="enable n-step iterative corrector", default=False, action="store_true")
    parser.add("-n", "--n-steps", dest="n_steps", help="number of steps in iterative unmasking (default 2) ", type=int, default=2)
    parser.add("-r", "--ranking", help="enable 2-step corrector with prediction ranking", default=False, action="store_true")
    parser.add("-v", "--verbose", help="enable verbose mode (prints predictions in the terminal)", default=False, action="store_true")
    args = parser.parse_args()
    
    if args.sources:
        sources = args.sources
        data_params = ""
    elif args.input_file:
        dataset = load_dataset('text', data_files={"sources": args.input_file})
        sources = dataset["sources"]["text"]
        #with open(args.input_file) as file:
        #    sources = [ line for line in file ] 
        data_params = '.'.join(os.path.basename(args.input_file).split('.')[1:-1])
    else:
        parser.print_usage()
        sys.exit("ERROR: No source sentences provided.")
    
    models = utils.init_model_list(args.model_names, args.topk, args.verbose)
    print("Initializing models...")
    pprint(models)
    plots_output_dir = os.path.join(args.output_dir, "plots")
    predictions_output_dir = os.path.join(args.output_dir, "predictions")
    hypotheses = {}

    if args.iterative:
        if len(args.alphas) < args.n_steps or len(models) < args.n_steps:
            sys.exit("ERROR: The number of models and alphas should be at least equal to the number of iteration steps.")
        for n_alphas in itertools.product(args.alphas, repeat=args.n_steps):
            alpha_dir = "alphas" + "_" + "_".join([ str(alpha) for alpha in n_alphas ])
            hypotheses[str(n_alphas)] = {}
            for n_models in itertools.permutations(models, args.n_steps):
                print("Generating mask predictions with " + str(args.n_steps) + "-step iterative unmasking with (" + ",".join([ utils.CorrectorModels(n_models[i]["name"]).name for i in range(args.n_steps)]) + ") for alphas " + str(n_alphas) + "...")
                for (model, alpha) in zip(n_models, n_alphas):
                    model["corrector"].alpha = alpha
                hypotheses[str(n_alphas)].update(utils.n_step_unmask_batch(n_models, sources))
            utils.write_all(hypotheses, n_alphas, data_params, os.path.join(predictions_output_dir, alpha_dir))
            if args.plots :
                utils.plot_all(sources, hypotheses, n_alphas, os.path.join(plots_output_dir, alpha_dir))
        if len(args.alphas) > 1 and args.plots:
            utils.plot_all_by_alpha(sources, hypotheses, plots_output_dir)
    elif args.ranking:
        for alpha in args.alphas:
            print("Generating mask predictions with alpha = " + str(alpha) + "...")
            alpha_dir = "alpha_" + str(alpha)
            hypotheses[str(alpha)] = {}
            for model_pair in itertools.permutations(models, 2):
                model_pair[0]["corrector"].alpha = alpha
                hypotheses[str(alpha)].update(utils.rank_unmask_batch(model_pair, sources))
            utils.write_all(hypotheses, alpha, data_params, os.path.join(predictions_output_dir, alpha_dir))
            if args.plots :
                utils.plot_all(sources, hypotheses, alpha, os.path.join(plots_output_dir, alpha_dir))
        if len(args.alphas) > 1 and args.plots:
            utils.plot_all_by_alpha(sources, hypotheses, plots_output_dir)
    else:
        #with multiprocessing.Pool() as pool:
        #    pool.map(functools.partial(utils.generate, sources=sources, models=models, hypotheses=hypotheses), args.alphas)
        for alpha in args.alphas:
            for model in models:
                model["corrector"].alpha = alpha
            print("Generating mask predictions with alpha = " + str(alpha) + "...")
            hypotheses[str(alpha)] = utils.unmask_batch(models, sources)
            alpha_dir = "alpha_" + str(alpha)
            utils.write_all(hypotheses, alpha, data_params, os.path.join(predictions_output_dir, alpha_dir))
            if args.plots :
                utils.plot_all(sources, hypotheses, alpha, os.path.join(plots_output_dir, alpha_dir))
        if len(args.alphas) > 1 and args.plots:
            utils.plot_all_by_alpha(sources, hypotheses, plots_output_dir)
    
    if args.verbose:
        pprint(hypotheses)
    print("Done...")
    
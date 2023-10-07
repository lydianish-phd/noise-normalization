import torch, os, configargparse
import numpy as np
import pandas as pd
from embed import embed_sentences
from score import read_embeddings
from sklearn.metrics.pairwise import paired_cosine_distances
from pathlib import Path

if __name__ == "__main__":
	parser = configargparse.ArgParser()
	parser.add("--input-tok-dir", dest="input_tok_dir", help="path to tokenized data directory", type=str)
	parser.add("--teacher-model", dest="teacher_model", help="name of teacher model", type=str, default="laser")
	parser.add("--teacher-model-path", dest="teacher_model_path", help="path to teacher model", type=str, default="/home/lnishimw/scratch/LASER/models/laser2.pt")
	parser.add("--teacher-vocab", dest="teacher_vocab", help="path of teacher model vocabulary", type=str, default="/home/lnishimw/scratch/LASER/models/laser2.cvocab")
	parser.add("--student-model", dest="student_model", help="name of student model", type=str)
	parser.add("--student-model-dir", dest="student_model_dir", help="path to student model checkpoints directory", type=str)
	parser.add("--student-vocab", dest="student_vocab", help="path of student model vocabulary", type=str)
	parser.add("--ugc-file", dest="ugc_file", help="name of UGC data file", type=str)
	parser.add("--std-file", dest="std_file", help="name of standard data file", type=str)
	parser.add("--output-dir", dest="output_dir", help="path to directory to save embeddings and results", type=str)
	args = parser.parse_args()
	
	src_ugc_tok_file = os.path.join(args.input_tok_dir, args.student_model, args.ugc_file)
	src_std_tok_file = os.path.join(args.input_tok_dir, args.student_model, args.std_file)
	tgt_tok_file = os.path.join(args.input_tok_dir, args.teacher_model, args.std_file)

	src_embed_dir = os.path.join(args.output_dir, "embeddings", args.student_model)
	tgt_embed_dir = os.path.join(args.output_dir, "embeddings", args.teacher_model)
	Path(src_embed_dir).mkdir(parents=True, exist_ok=True)
	Path(tgt_embed_dir).mkdir(parents=True, exist_ok=True)
	#os.makedirs(src_embed_dir, exist_ok=True)
	#os.makedirs(tgt_embed_dir, exist_ok=True)

	ugc_filename = os.path.basename(args.ugc_file)
	std_filename = os.path.basename(args.std_file)
	tgt_embed_file =  os.path.join(tgt_embed_dir, std_filename + ".bin")

	src_score_dir = os.path.join(args.output_dir, "scores", args.student_model)
	Path(src_score_dir).mkdir(parents=True, exist_ok=True)
	#os.makedirs(src_score_dir, exist_ok=True)
	output_score_file = os.path.join(src_score_dir, "train_valid.csv")

	if not os.path.exists(tgt_embed_file):
		embed_sentences(
		ifname=tgt_tok_file,
		encoder_path=args.teacher_model_path,
		vocab_file=args.teacher_vocab,
		verbose=True,
		output=tgt_embed_file
		)

	results = []

	for f in os.scandir(args.student_model_dir):
		print("Validating", f.name)

		src_model_file = f.path
		model = torch.load(src_model_file)
		epoch = int(model["extra_state"]["train_iterator"]["epoch"])
		steps = int(model["optimizer_history"][-1]["num_updates"])
		train_distil_loss = model["extra_state"]['metrics']['train'][2][-1]['val'].numpy()
		del model

		src_ugc_embed_file = os.path.join(src_embed_dir, '_'.join([str(epoch), str(steps), ugc_filename + ".bin"]))
		src_std_embed_file = os.path.join(src_embed_dir, '_'.join([str(epoch), str(steps), std_filename + ".bin"]))

		if not os.path.exists(src_std_embed_file):
			embed_sentences(
			ifname=src_std_tok_file,
			encoder_path=src_model_file,
			vocab_file=args.student_vocab,
			verbose=True,
			output=src_std_embed_file
			)

		if not os.path.exists(src_ugc_embed_file):
			embed_sentences(
			ifname=src_ugc_tok_file,
			encoder_path=src_model_file,
			vocab_file=args.student_vocab,
			verbose=True,
			output=src_ugc_embed_file
			)

		X_gold = read_embeddings(tgt_embed_file)
		X_std = read_embeddings(src_std_embed_file)
		X_ugc = read_embeddings(src_ugc_embed_file)

		cos_std_gold = paired_cosine_distances(X_std, X_gold).mean()
		cos_ugc_gold = paired_cosine_distances(X_ugc, X_gold).mean()
		cos_std_ugc = paired_cosine_distances(X_std, X_ugc).mean()

		cos_barycentre = np.average([cos_std_gold, cos_ugc_gold, cos_std_ugc], weights=[1, 1, 8])

		results.append({
		"epoch": epoch, 
		"steps": steps, 
		"cos_std_gold": cos_std_gold,
		"cos_ugc_gold": cos_ugc_gold,
		"cos_std_ugc": cos_std_ugc,
		"train_distil_loss": train_distil_loss,
		"valid_distil_loss": cos_barycentre
		})

	results_df = pd.DataFrame(results)
	print("Writing results of all checkpoints...")
	results_df.to_csv(output_score_file)

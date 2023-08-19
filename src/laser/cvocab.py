import os

input_dir = "/home/lnishimw/scratch/models/checkpoints/bert-base-cased/"
vocab_file = os.path.join(input_dir, "vocab.txt")
new_vocab_file = os.path.join(input_dir, "bert.cvocab")

with open(vocab_file, "r") as f1, open(new_vocab_file, "w") as f2:
    lines = f1.read().splitlines()
    for line in lines:
        f2.write(line + " 1\n")
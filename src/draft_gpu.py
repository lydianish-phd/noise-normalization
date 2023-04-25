import utils
import torch
import numpy as np
from transformers import AutoTokenizer, BartForConditionalGeneration
from pprint import pprint
import pdb

model_name = utils.CorrectorModels.BART.value
model = BartForConditionalGeneration.from_pretrained(model_name, forced_bos_token_id=0)
tokenizer = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)

source = "see u"
target = "tomorrow"

masked_source = ["see u <mask>"]
inputs = tokenizer(masked_source, return_tensors='pt')
outputs = model(**inputs)

pdb.set_trace()
cg_prediction = model.generate(**inputs, num_beams=5, num_return_sequences=5, max_new_tokens=128)
output_sentences = tokenizer.batch_decode(cg_prediction, skip_special_tokens=True)
source_sentence = ' '.join([source, target])
output_sentences_scores = [ {"sentence" : s, "score" : utils.normalized_edit_distance(s.strip(), source_sentence.strip()) } for s in output_sentences]
sorted_output_sentences = sorted(output_sentences_scores, key=lambda s : s["score"], reverse=True)
pprint(sorted_output_sentences)
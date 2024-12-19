
import torch
from transformers import (
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    MBartForConditionalGeneration,
    MBart50TokenizerFast
)


WORD_SEPARATOR = "</w>"
MASK_TOKEN = "<mask>"
class MultiLexNormTokenizer:
    def __init__(
        self,
        model_path="facebook/mbart-large-50",
        lang="en_XX"
    ):
        self.tokenizer = MBart50TokenizerFast.from_pretrained(model_path, src_lang=lang, tgt_lang=lang)
        self.tokenizer.add_special_tokens({'additional_special_tokens': [WORD_SEPARATOR]})
        self.tokenizer.sep_token = WORD_SEPARATOR

    def tokenize(self, list_of_split_texts, padding : bool | str = True):
        return self.tokenizer.batch_encode_plus(
            self._prepare_inputs(list_of_split_texts), 
            return_tensors="pt", 
            padding=padding, 
            truncation=True
        )
    
    def detokenize(self, list_of_token_ids):
        outputs = self.tokenizer.batch_decode(list_of_token_ids, skip_special_tokens=False)
        return [ [word.strip() for word in self._clean_and_split_output(text)] for text in outputs]

    def _clean_and_split_output(self, text):
        text = text.replace(self.tokenizer.src_lang, '').replace(self.tokenizer.eos_token, '')
        return text.split(self.tokenizer.sep_token)
    
    def _prepare_inputs(self, list_of_split_texts):
        return [ f' {self.tokenizer.sep_token} '.join(words) for words in list_of_split_texts]


class DataCollatorForMultiLexNorm(DataCollatorForSeq2Seq):
    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self.tokenizer = tokenizer

    def __call__(self, features):
        labels = [feature.pop("labels") for feature in features]
        batch = super().__call__(features)
        batch["labels"] = labels
        return batch

def split_input(text):
    return text.split()

def corrupt_one_to_one(span):
    return span.upper()

def corrupt_one_to_many(span):
    return span[:3] + ' ' + span[3:]

def corrupt_many_to_one(span):
    return span.replace(' ', '')

def mask_or_corrupt(span, span_len, mask_prob=0.35, corrupt_prob=0.9, mask_token=MASK_TOKEN):
    if torch.rand(1) < mask_prob:
        span = mask_token
    else:
        if span_len == 1:
            if torch.rand(1) < corrupt_prob:
                span = corrupt_one_to_one(span)
            else:
                span = corrupt_one_to_many(span)
        if span_len > 1:
            span = corrupt_many_to_one(span)

    return span.split()

def preprocess_input(text):
    src_text = []
    tgt_text = []
    words = split_input(text)
    span_start_idx = 0
    span_len = 0
    while span_start_idx < len(words):
        span_len = int(torch.poisson(torch.tensor([1.0])).item())
        span_len = min(span_len, len(words) - span_start_idx)
        if span_len > 0:
            span = ' '.join(words[span_start_idx:span_start_idx+span_len])
            new_span_words = mask_or_corrupt(span, span_len)
            src_text.extend(new_span_words)
            tgt_text.append(span)
            tgt_text.extend([''] * (len(new_span_words) - 1))
            span_start_idx += span_len
        else:
            src_text.append(words[span_start_idx])
            tgt_text.append(words[span_start_idx])
            span_start_idx +=1
    return src_text, tgt_text

    
def preprocess_monolingual_data(examples, tokenizer):
    src_texts = []
    tgt_texts = []
    for text in examples['text']:
        src_text, tgt_text = preprocess_input(text)
        src_texts.append(src_text)
        tgt_texts.append(tgt_text)

    model_inputs = tokenizer.tokenize(src_texts)
    labels = tokenizer.tokenize(tgt_texts, padding="max_length")
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


    
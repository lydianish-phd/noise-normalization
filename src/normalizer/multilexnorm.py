
import torch
from transformers import (
    MBart50TokenizerFast
)

WORD_SEPARATOR = "</w>"
MASK_TOKEN = "<mask>"
MAX_LEN = 1024

def init_multilexnorm_tokenizer(
    model_name_or_path: str = "facebook/mbart-large-50",
    lang: str = "en_XX",
    sep_token: str = WORD_SEPARATOR,
    ):
    return MBart50TokenizerFast.from_pretrained(
        model_name_or_path,
        src_lang=lang,
        tgt_lang=lang,
        sep_token=sep_token,
        additional_special_tokens=[sep_token]
    )
   
    # def detokenize(self, list_of_token_ids):
    #     outputs = self.tokenizer.batch_decode(list_of_token_ids, skip_special_tokens=False)
    #     return [ [word.strip() for word in self._clean_and_split_output(text)] for text in outputs]

    # def _clean_and_split_output(self, text):
    #     text = text.replace(self.tokenizer.src_lang, '').replace(self.tokenizer.eos_token, '')
    #     return text.split(self.tokenizer.sep_token)
    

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

def preprocess_input(text, sep_token=WORD_SEPARATOR):
    src_words = []
    tgt_words = []
    words = split_input(text)
    span_start_idx = 0
    span_len = 0
    while span_start_idx < len(words):
        span_len = int(torch.poisson(torch.tensor([1.0])).item())
        span_len = min(span_len, len(words) - span_start_idx)
        if span_len > 0:
            span = ' '.join(words[span_start_idx:span_start_idx+span_len])
            new_span_words = mask_or_corrupt(span, span_len)
            src_words.extend(new_span_words)
            tgt_words.append(span)
            tgt_words.extend([''] * (len(new_span_words) - 1))
            span_start_idx += span_len
        else:
            src_words.append(words[span_start_idx])
            tgt_words.append(words[span_start_idx])
            span_start_idx +=1
    src_text = _join_input_words(src_words, sep_token)
    tgt_text = _join_input_words(tgt_words, sep_token)
    return src_text, tgt_text

def _join_input_words(words, sep_token=WORD_SEPARATOR):
    return f'{sep_token}'.join(words)

def preprocess_monolingual_data(examples, tokenizer):
    src_texts = []
    tgt_texts = []
    for text in examples['text']:
        src_text, tgt_text = preprocess_input(text)
        src_texts.append(src_text)
        tgt_texts.append(tgt_text)

    model_inputs = tokenizer(src_texts, return_tensors="pt", padding="max_length", truncation=True)
    labels = tokenizer(tgt_texts, return_tensors="pt", padding="max_length", truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs



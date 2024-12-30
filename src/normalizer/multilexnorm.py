
import torch
from transformers import (
    MBart50TokenizerFast,
    MBartForConditionalGeneration,
)
import evaluate
from accelerate import Accelerator


WORD_SEPARATOR = "<s>" # mBART's unused CLS token as separator token for words
MASK_TOKEN = "<mask>"
EOS_TOKEN = "</s>"
MAX_LEN = 512

class MultiLexNormalizer:
    def __init__(
            self,
            model_name_or_path: str = "facebook/mbart-large-50",
            lang: str = "en_XX",
            sep_token: str = WORD_SEPARATOR,
            metric: str = "chrf",
            accelerator: Accelerator = None
    ):
        self.tokenizer = MBart50TokenizerFast.from_pretrained(
            model_name_or_path,
            src_lang=lang,
            tgt_lang=lang,
            sep_token=sep_token,
        )
        self.model = MBartForConditionalGeneration.from_pretrained(model_name_or_path)
        if accelerator is None:
            self.metric = evaluate.load(metric)
        else:
            self.metric = evaluate.load(
                metric, 
                process_id=accelerator.process_index,
                num_process=accelerator.num_processes,
                keep_in_memory=True
            )

    def preprocess_train_data(self, examples):
        src_texts = []
        tgt_texts = []
        for text in examples['text']:
            src_text, tgt_text = self._preprocess_input(text, mask_prob=0.35)
            src_texts.append(src_text)
            tgt_texts.append(tgt_text)
        model_inputs = self.tokenizer(src_texts, return_tensors="pt", padding="max_length", truncation=True)
        labels = self.tokenizer(tgt_texts, return_tensors="pt", padding="max_length", truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    def postprocess_text(self, preds, labels):
        preds = [ ' '.join(self._postprocess_output(text)) for text in preds ]
        labels = [ [' '.join(self._postprocess_output(text))] for text in labels ]
        return preds, labels
    
    def compute_metrics(self, eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = self.tokenizer.batch_decode(preds, skip_special_tokens=False)
        # Replace -100 in the labels as we can't decode them.
        labels[labels == -100] = self.tokenizer.pad_token_id
        decoded_labels = self.tokenizer.batch_decode(labels, skip_special_tokens=False)
        decoded_preds, decoded_labels = self.postprocess_text(decoded_preds, decoded_labels)
        if self.metric.name == "chr_f":
            metric_name = "chrf++" # word_order=2
            result = self.metric.compute(predictions=decoded_preds, references=decoded_labels, word_order=2) 
        else:
            metric_name = self.metric.name
            result = self.metric.compute(predictions=decoded_preds, references=decoded_labels)
        return {metric_name: result["score"]}
    
    ## ----------------- Private Methods ----------------- ##

    def _preprocess_input(self, text, mask_prob=0.35):
        src_words = []
        tgt_words = []
        words = self._split_input(text)
        local_alphabet = list(set(list(text)))
        span_start_idx = 0
        span_len = 0
        while span_start_idx < len(words):
            span_len = int(torch.poisson(torch.tensor([1.0])).item())
            span_len = min(span_len, len(words) - span_start_idx)
            if span_len > 0:
                span = ' '.join(words[span_start_idx:span_start_idx+span_len])
                new_span_words = self._mask_or_corrupt(span, span_len, local_alphabet, mask_prob)
                src_words.extend(new_span_words)
                tgt_words.append(span)
                tgt_words.extend([''] * (len(new_span_words) - 1))
                span_start_idx += span_len
            else:
                src_words.append(words[span_start_idx])
                tgt_words.append(words[span_start_idx])
                span_start_idx +=1
        src_text = self._join_input_words(src_words)
        tgt_text = self._join_input_words(tgt_words)
        return src_text, tgt_text
    
    def _mask_or_corrupt(self, span, span_len, local_alphabet, mask_prob=0.35):
        if torch.rand(1) < mask_prob:
            span = self.tokenizer.mask_token
        else:
            if span_len == 1:
                span = corrupt_one_to_one_or_many(span, local_alphabet)
            elif span_len > 1:
                span = corrupt_many_to_one(span, local_alphabet)
        return span.split()

    def _split_input(self, text):
        return text.split()

    def _join_input_words(self, words):
        return f'{self.tokenizer.sep_token}'.join(words)
    
    def _postprocess_output(self, text):
        text = text.replace(self.tokenizer.src_lang, '').replace(self.tokenizer.eos_token, '')
        return [ word.strip() for word in text.split(self.tokenizer.sep_token) ]


## ----------------- Transformations ----------------- ##

def character_substitution(span, local_alphabet):
    # if local_alphabet is not provided, use the characters in the span
    if local_alphabet is None:
        local_alphabet = set(list(span))
    # select a random index to replace
    idx = torch.randint(0, len(span), (1,)).item()
    # select a random character to replace with
    new_char = torch.randint(0, len(local_alphabet), (1,)).item()
    new_span = span[:idx] + local_alphabet[new_char] + span[idx+1:]
    return new_span

def character_insertion(span, local_alphabet):
    # if local_alphabet is not provided, use the characters in the span
    if local_alphabet is None:
        local_alphabet = set(list(span))
    # select a random index to insert
    idx = torch.randint(0, len(span), (1,)).item()
    # select a random character to insert
    new_char = torch.randint(0, len(local_alphabet), (1,)).item()
    new_span = span[:idx] + local_alphabet[new_char] + span[idx:]
    return new_span

def character_deletion(span, local_alphabet=None):
    if len(span) < 2:
        return span
    # select a random index to delete
    idx = torch.randint(0, len(span), (1,)).item()
    new_span = span[:idx] + span[idx+1:]
    return new_span

def character_swap(span, local_alphabet=None):
    if len(span) < 2:
        return span
    # select a random index to swap with the next character
    idx = torch.randint(0, len(span)-1, (1,)).item()
    new_span = span[:idx] + span[idx+1] + span[idx] + span[idx+2:]
    return new_span

def character_repetition(span, local_alphabet=None):
    # select a random index to repeat and the number of repetitions
    idx = torch.randint(0, len(span), (1,)).item()
    num_reps = torch.randint(1, 4, (1,)).item()
    new_span = span[:idx] + span[idx] * num_reps + span[idx:]
    return new_span

def character_swap_case(span, local_alphabet=None):
    # select a random index to swap case
    idx = torch.randint(0, len(span), (1,)).item()
    new_span = span[:idx] + span[idx].swapcase() + span[idx+1:]
    return new_span

def all_caps_or_lowercase(span, local_alphabet=None):
    # select whether to convert to all caps or lowercase
    new_span = span.upper() if torch.rand(1) < 0.5 else span.lower()
    return new_span

def word_truncation(span, local_alphabet=None):
    if len(span) < 2:
        return span
    # select a random index to truncate starting from half the word length
    idx = torch.randint(len(span)//2, len(span), (1,)).item()
    new_span = span[:idx]
    return new_span

def space_deletion(span, local_alphabet=None):
    # delete all spaces
    new_span = span.replace(' ', '')
    return new_span

def acronymization(span, local_alphabet=None):
    # create a new string with the first letter of each word
    new_span = ''.join([word[0] for word in span.split()])
    return new_span

TRANSFORMATIONS_ONE_TO_ONE_OR_MANY = [
    character_substitution,
    character_insertion,
    character_deletion,
    character_swap,
    character_repetition,
    character_swap_case,
    all_caps_or_lowercase,
    word_truncation,
]

TRANSFORMATIONS_MANY_TO_ONE = [
    space_deletion,
    acronymization,
]

def corrupt_one_to_one_or_many(span, local_alphabet):
    transformation = torch.randint(0, len(TRANSFORMATIONS_ONE_TO_ONE_OR_MANY), (1,)).item()
    return TRANSFORMATIONS_ONE_TO_ONE_OR_MANY[transformation](span, local_alphabet)

def corrupt_many_to_one(span, local_alphabet):
    transformation = torch.randint(0, len(TRANSFORMATIONS_MANY_TO_ONE), (1,)).item()
    return TRANSFORMATIONS_MANY_TO_ONE[transformation](span, local_alphabet)


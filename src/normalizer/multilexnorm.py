
import torch
from transformers import (
    MBart50TokenizerFast
)


## ----------------- Tokenizer ----------------- ##

WORD_SEPARATOR = "<s>" # mBART's unused CLS token as separator token for words
MASK_TOKEN = "<mask>"
MAX_LEN = 512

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
    )
   
    # def detokenize(self, list_of_token_ids):
    #     outputs = self.tokenizer.batch_decode(list_of_token_ids, skip_special_tokens=False)
    #     return [ [word.strip() for word in self._clean_and_split_output(text)] for text in outputs]

    # def _clean_and_split_output(self, text):
    #     text = text.replace(self.tokenizer.src_lang, '').replace(self.tokenizer.eos_token, '')
    #     return text.split(self.tokenizer.sep_token)
    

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


## ----------------- Preprocessing ----------------- ##


def preprocess_train_data(examples, tokenizer):
    src_texts = []
    tgt_texts = []
    for text in examples['text']:
        src_text, tgt_text = _preprocess_input(text)
        src_texts.append(src_text)
        tgt_texts.append(tgt_text)

    model_inputs = tokenizer(src_texts, return_tensors="pt", padding="max_length", truncation=True)
    labels = tokenizer(tgt_texts, return_tensors="pt", padding="max_length", truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def _preprocess_input(text, sep_token=WORD_SEPARATOR, mask_prob=0.35, mask_token=MASK_TOKEN):
    src_words = []
    tgt_words = []
    words = _split_input(text)
    local_alphabet = list(set(list(text)))
    span_start_idx = 0
    span_len = 0
    while span_start_idx < len(words):
        span_len = int(torch.poisson(torch.tensor([1.0])).item())
        span_len = min(span_len, len(words) - span_start_idx)
        if span_len > 0:
            span = ' '.join(words[span_start_idx:span_start_idx+span_len])
            new_span_words = _mask_or_corrupt(span, span_len, local_alphabet, mask_prob, mask_token)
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


def _mask_or_corrupt(span, span_len, local_alphabet, mask_prob=0.35, mask_token=MASK_TOKEN):
    if torch.rand(1) < mask_prob:
        span = mask_token
    else:
        if span_len == 1:
            span = corrupt_one_to_one_or_many(span, local_alphabet)
        elif span_len > 1:
            span = corrupt_many_to_one(span, local_alphabet)
    return span.split()

def _split_input(text):
    return text.split()

def _join_input_words(words, sep_token=WORD_SEPARATOR):
    return f'{sep_token}'.join(words)



import torch
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
WORD_SEPARATOR = "</w>"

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
        text = text.replace(self.tokenizer.src_lang, '').replace(self.tokenizer.tgt_lang, '')
        text = text.replace(self.tokenizer.eos_token, '')
        return text.split(self.tokenizer.sep_token)
    
    def _prepare_inputs(self, list_of_split_texts):
        return [ f' {self.tokenizer.sep_token} '.join(words) for words in list_of_split_texts]
    
    def _split_inputs(self, list_of_texts):
        return [ text.split() for text in list_of_texts]
    
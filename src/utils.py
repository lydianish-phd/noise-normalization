import torch, os, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import locale
import seaborn as sns
from transformers import AutoModelForTokenClassification, AutoModelForMaskedLM, AutoTokenizer, BartForConditionalGeneration
from datasets import load_dataset
import evaluate
from enum import Enum
from jellyfish import damerau_levenshtein_distance, levenshtein_distance
from colorama import Fore, Style
from nltk.tokenize import TweetTokenizer
import nltk; nltk.download('punkt')
from nltk.translate import Alignment, alignment_error_rate
import ctypes; libgcc_s = ctypes.CDLL('libgcc_s.so.1') # to use COMET


#-----------------------------------------#
#--------------- CONSTANTS ---------------#
#-----------------------------------------#

TWEET_TOKENIZER = TweetTokenizer()

# 15 colors and 12 markers
COLORS = list({
    'tab:blue': '#1f77b4',
    'tab:orange': '#ff7f0e',
    'tab:green': '#2ca02c',
    'tab:red': '#d62728',
    'tab:purple': '#9467bd',
    'tab:brown': '#8c564b',
    'tab:pink': '#e377c2',
    'tab:gray': '#7f7f7f',
    'tab:olive': '#bcbd22',
    'tab:cyan': '#17becf', # 10
    'xkcd:darkgreen': '#054907',
    'chocolate': '#D2691E',
    'maroon': '#800000',
    'teal': '#008080',
    'mediumblue': '#0000CD',
})

MARKERS = list('o^PDsp*X>h')

""" def _colors(i):
    if i >= len(COLORS):
        random.Random(i//len(COLORS)+1).shuffle(COLORS) 
        return(COLORS[i%len(COLORS)])
    return COLORS[i]
 """

GRAYS = [ 'lightgray', 'black', 'darkgray', 'dimgray', 'silver', 'gray' ]

def _colors(i, n_models=10, grayscale=False):
    if grayscale:
        return GRAYS[i]
    if n_models < len(COLORS):
        return COLORS[i]
    return plt.cm.tab20(i)

def _markers(i):
    return MARKERS[i%len(MARKERS)]


def _metrics_names(m, lang="en_US"):
    if lang == "fr_FR":
        if m == "precision":
            return "précision"
        if m == "recall":
            return "rappel"
        if m == "fscore":
            return "f-mesure"
        if m == "accuracy":
            return "exactitude"
        return m
    else:
        if m == "fscore":
            return "f-score"
        return m
        

def _metrics_labels(m, lang="en_US"):
    if m == "sacrebleu":
        return "BLEU"
    else:
        return _metrics_names(m, lang).upper()

def _format_float(x, lang="en_US"):
    output = "{:.2f}".format(x)
    if lang == "fr_FR":
        return output.replace('.', ',')
    return output


FIG_SIZE_HORIZ = (12, 6)
FIG_SIZE_VERTIC = (10, 12)

# Labels : binary token classification

class BinaryNoiseLabels(Enum):
    NOT_NOISY = 0
    B_NOISY = 1
    I_NOISY = 2 # only used at token level

BINARY_NOISE_LABELS = [ 'O' if model.name == BinaryNoiseLabels.NOT_NOISY.name else model.name.replace('_','-') for model in list(BinaryNoiseLabels) ]

# Labels : multi-class token classification

class MultiNoiseLabels(Enum):
     NOT_NOISY = 0
     B_NOISY = 1
     I_NOISY = 2

MULTI_NOISE_LABELS = [ 'O' if model.name == MultiNoiseLabels.NOT_NOISY.name else model.name.replace('_','-') for model in list(MultiNoiseLabels) ]

BIO_LABELS = "OBI"
class DetectorModels(Enum):
    BERT = "bert-base-uncased"
    ELECTRA = "google/electra-base-generator"

DETECTOR_MODEL_NAMES = [ model.name for model in list(DetectorModels) ]

class CorrectorModels(Enum):
    BERT = "bert-base-uncased"
    BERTWEET = "vinai/bertweet-base"
    ROBERTA = "roberta-base"
    TWITTER_ROBERTA = "cardiffnlp/twitter-roberta-base"
    BART = "facebook/bart-base"
    SPANBERT = "SpanBERT/spanbert-base-cased"
    ELECTRA = "google/electra-base-generator"
    DEBERTA = "microsoft/deberta-v3-base"
    BERT_WWM = "/scratch/lnishimw/experiments/noise-normalization/corrector/experiment_017/models"
    SPANBERT_WWM = "/scratch/lnishimw/experiments/noise-normalization/corrector/experiment_017b/models"
    ELECTRA_WWM = "/scratch/lnishimw/experiments/noise-normalization/corrector/experiment_017c/models"
    BARTENSHTEIN = "/scratch/lnishimw/experiments/noise-normalization/corrector/experiment_016d/models"

CORRECTOR_MODEL_NAMES = [ model.name for model in list(CorrectorModels) ]

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

NEW_WORD_MARKER = ". "
NOISY_LABEL = 1
INVALID_WORD_ID = - (512 + 1)

#-----------------------------------------#
#---------------- CLASSES ----------------#
#-----------------------------------------#

class Model(object):
    def __init__(self, verbose=False):
        self.verbose = verbose
    
    def __str__(self):
        output = ""
        for key, value in self.__dict__.items():
            if key not in ["model", "tokenizer"]:
                output += "\t" + key + ": " + str(value) + "\n"
        return output
    
    #---------- Properties ----------#
    @property
    def verbose(self):
        return self._verbose
    
    @verbose.setter
    def verbose(self, v):
        self._verbose = v

    #---------- Helper functions ----------#
    def _sentence_tokens(self, source):
        source_split = source.split()
        if len(source_split) > 1:
            source_split = source_split[:1] + list(map(lambda x: NEW_WORD_MARKER + x, source_split[1:]))
        input_ids = self.tokenizer(source_split)["input_ids"]
        n_words = len(input_ids)
        word_ids = []
        sentence_tokens = [ input_ids[0][0] ] # bos token
        word_ids.append(INVALID_WORD_ID)
        # tokens of the first word:
        for token in input_ids[0][1:-1]: # remove bos and eos tokens
            sentence_tokens.append(token)
            word_ids.append(0)
        # tokens of subsequent words:
        for i in range(1, n_words): 
            for token in input_ids[i][2:-1]: # remove bos and eos tokens, as well as the added '.' at the beginning
                sentence_tokens.append(token)
                word_ids.append(i)
        sentence_tokens += [ input_ids[-1][-1] ] # eos token
        word_ids.append(INVALID_WORD_ID)
        return {
            "input_ids": torch.LongTensor([sentence_tokens]), 
            "word_ids": torch.LongTensor(word_ids)
        }

#--------------- Detector class ---------------#
class Detector(Model):
    def __init__(self, model_path, verbose=False):
        super().__init__(verbose=verbose)
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_path)

    def __str__(self):
        return "Detector object :" + "\n" + super().__str__()

    #---------- Main functions ----------#
    def detect_noise(self, rows):
        return self._detect_noise(rows["input_sentence"])
    
    #---------- Helper functions ----------#
    def _detect_noise(self, input_sentence):
        inputs = self._sentence_tokens(input_sentence)
        outputs = self.model(inputs["input_ids"])
        predictions = torch.argmax(outputs.logits, dim=2).squeeze()
        return self._noise_labels_and_indices(predictions, inputs["word_ids"])
    
    def _noise_labels_and_indices(self, predictions, word_ids):
        prediction_noise_indices = torch.where(torch.logical_and(word_ids >= 0, predictions != 0))
        noise_word_ids = word_ids[prediction_noise_indices].unique()
        noise_labels = torch.zeros(word_ids[1:-1].unique().size(), dtype=torch.int)
        noise_labels[noise_word_ids.tolist()] = NOISY_LABEL # TO DO FOR MULTI-CLASS  
        return {
            "noise_labels": noise_labels,
            "noise_indices": noise_word_ids
        }

#--------------- Corrector class ---------------#
class Corrector(Model):
    def __init__(self, model_name, topk=5, alpha=0.0, aligned=False, verbose=False):
        super().__init__(verbose=verbose)
        self.model_name = model_name
        if (model_name == CorrectorModels.BART.value):
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)#, add_prefix_space=True)
            self.model = BartForConditionalGeneration.from_pretrained(model_name, forced_bos_token_id=0)
        elif (model_name == CorrectorModels.BERTWEET.value):
                self.tokenizer = AutoTokenizer.from_pretrained(model_name, normalization=False)
                self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        self._topk = topk
        self._alpha = alpha
        self._aligned = aligned
    
    def __str__(self):
        return "Corrector object :" + "\n" + super().__str__()

    #---------- Properties ----------#
    @property
    def topk(self):
        return self._topk
    
    @topk.setter
    def topk(self, k):
        self._topk = k

    @property
    def alpha(self):
        return self._alpha
    
    @alpha.setter
    def alpha(self, a):
        self._alpha = a
    
    @property
    def aligned(self):
        return self._aligned
    
    @aligned.setter
    def aligned(self, a):
        self._aligned = a
    
    #---------- Main functions ----------#
    def mask_and_tokenize(self, rows):
        return self._mask_and_tokenize(rows["input_sentence"], torch.LongTensor(rows["noise_indices"]))

    def normalize_noise(self, rows):
        return self._unmask_tokens(rows["noise_words"], torch.LongTensor(rows["input_ids"]), rows["input_noise_indices"])

    def output_sentences(self, rows):
        return self._decode_sentences(rows["input_sentence"], rows["noise_indices"], torch.LongTensor(rows["predictions"]), torch.Tensor(rows["scores"]))
            
    def top_output_sentence(self, rows):
        return self._top_output_sentence(rows["input_sentence"], rows["output_sentences"])
    
    #---------- Helper functions ----------#
    def _mask_and_tokenize(self, input_sentence, noise_indices):
        if noise_indices.nelement() != 0:
            words = input_sentence.split()
            noise_words = [ words[i] for i in noise_indices ]
            batch_input_sentence = [ ' '.join(words[:i] + [self.tokenizer.mask_token] + words[i+1:]) for i in noise_indices ]
            batch_input_ids = []
            batch_word_ids = []
            for sentence in batch_input_sentence:
                inputs = self._sentence_tokens(sentence)
                batch_input_ids.append(inputs["input_ids"].squeeze())
                batch_word_ids.append(inputs["word_ids"].squeeze())
            input_ids = torch.nn.utils.rnn.pad_sequence(batch_input_ids, batch_first=True)
            word_ids = torch.nn.utils.rnn.pad_sequence(batch_word_ids, batch_first=True, padding_value=INVALID_WORD_ID)
            input_noise_indices = torch.where(input_ids == self.tokenizer.mask_token_id)
            input_noise_labels = torch.zeros(input_ids.size(), dtype=torch.int)
            input_noise_labels[input_noise_indices] = NOISY_LABEL
            return {
                "noise_words": noise_words,
                "input_ids": input_ids,
                "word_ids": word_ids,
                "input_noise_labels": input_noise_labels, # not currently used, but could be in the future (?)
                "input_noise_indices": input_noise_indices
            }
        else:
            return {
                "noise_words": [],
                "input_ids": [],
                "word_ids": [],
                "input_noise_labels": [],
                "input_noise_indices": []
            }

    def _unmask_tokens(self, noise_words, input_ids, input_noise_indices):
        if torch.LongTensor(input_noise_indices).nelement() != 0:
            token_predictions = self._model_probas(input_ids)
            mask_token_predictions = token_predictions[input_noise_indices]
            edit_distance_scores = self._edit_distance_scores(noise_words)
            prediction_scores = (1-self.alpha) * mask_token_predictions + self.alpha * edit_distance_scores
            top_k_predictions = torch.topk(prediction_scores, self.topk, dim=-1)
            return { 
                "predictions" : top_k_predictions.indices,
                "scores": top_k_predictions.values
            }
        else:
            return { 
                "predictions" : [],
                "scores": []
            }

    def _model_probas(self, batch):
        outputs = self.model(batch)
        return torch.nn.functional.softmax(outputs.logits, dim=-1)
    
    def _edit_distance_scores(self, target_words):
        vocab = [ k for k, _ in sorted(self.tokenizer.get_vocab().items(), key=lambda item: item[1]) ]
        return torch.from_numpy(np.array( [ [ normalized_edit_distance(target, word) for word in vocab ] for target in target_words ]))
    
    def _decode_sentences(self, input_sentence, noise_indices, predictions, scores):
        if torch.LongTensor(noise_indices).nelement() != 0:
            if self.aligned:
                words = input_sentence.split()
                sentences = np.tile(words, (self.topk, 1))
                for (i, j) in enumerate(noise_indices):
                    sentences[:,j] = self.tokenizer.decode(predictions[i])
            else:    
                output_ids, output_noise_indices = self._masked_input_sentence(input_sentence, noise_indices)
                output_ids[output_noise_indices] = predictions.flatten()
                sentences = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
            output_scores = torch.prod(scores, dim=0)
            return {
                "output_sentences":  sentences,
                "output_scores": output_scores
            }
        else:
            return {
                "output_sentences": np.array([[]], dtype=str) if self.aligned else [],
                "output_scores": []
            }

    def _masked_input_sentence(self, input_sentence, noise_indices):
        words = input_sentence.split()
        for i in noise_indices:
            words[i] = self.tokenizer.mask_token
        masked_input_sentence = ' '.join(words)
        collapsed_input_ids = self.tokenizer(masked_input_sentence, return_tensors="pt")["input_ids"]
        output_ids = collapsed_input_ids.tile((self.topk, 1))
        output_noise_indices = torch.where(output_ids == self.tokenizer.mask_token_id)
        return output_ids, output_noise_indices
    
    def _top_output_sentence(self, input_sentence, output_sentences):
        if output_sentences and output_sentences[0]:
            top_output_sentence = output_sentences[0] # TO DO
        else:
            top_output_sentence = input_sentence if not self.aligned else input_sentence.split()
        return {
            "top_output_sentence": top_output_sentence
        }
    
    ## the following functions need to be reviewed:
    def rank(self, outputs, ranking_fn=torch.sum):
        ranked_outputs = []
        for top_k_predictions in outputs:
            rankings = np.array([ self._rank_predictions(sentence, ranking_fn) for sentence in top_k_predictions["output_sentences"] ])
            ranking_indices = (np.expand_dims(np.arange(len(rankings)),1), rankings)
            ranked_sentences = {
                "predictions": top_k_predictions["predictions"][ranking_indices],
                "scores": top_k_predictions["scores"][ranking_indices],
                "output_sentences": top_k_predictions["output_sentences"][ranking_indices]
            }
            ranked_outputs.append(ranked_sentences)
        return ranked_outputs
    
    def _rank_predictions(self, mask_filled_predicitons, ranking_fn):
        '''
        scores the masked sources filled with the predictions of another model and ranks them
        '''
        inputs = self.tokenizer(mask_filled_predicitons.tolist(), return_tensors="pt", padding=True).to(DEVICE)
        token_predictions = self._model_probas(inputs)
        token_scores = self._input_probas(token_predictions, inputs["input_ids"])
        scores = ranking_fn(-torch.log(token_scores), dim=1)
        ranking = torch.argsort(scores.squeeze(), descending=True)
        return ranking.numpy()
    
    def _input_probas(self, token_predictions, input_ids):
        probas = token_predictions[torch.arange(token_predictions.shape[0]).unsqueeze(1),torch.arange(token_predictions.shape[1]).repeat(token_predictions.shape[0],1),input_ids]
        return probas[:,1:-1]

    def _unique_topk(self, predictions):
        '''
        in the event that the targets are actually top k predictions from a previous iteration, 
        we flatten them and select the new top k predictions from all those options.
        TO DO: find a more efficient implementation of this!
        '''
        flat_prediction_values = predictions.values.flatten(1)
        flat_prediction_indices = predictions.indices.flatten(1)
        flat_indices_i = torch.arange(self._n_words).unsqueeze(1)
        flat_indices_j = torch.tensor([], dtype=torch.int64)
        top_k_tokens = torch.tensor([], dtype=torch.int64)
        top_k_scores = torch.tensor([])
        remaining_k = self.topk
        while remaining_k > 0:
            all_top_k_predictions = torch.topk(flat_prediction_values, k=1, dim=-1)
            flat_indices_j = torch.cat((flat_indices_j, all_top_k_predictions.indices), dim=1)
            top_k_tokens = torch.cat((top_k_tokens, flat_prediction_indices[(flat_indices_i, flat_indices_j[:,-1].unsqueeze(1))]), dim=1)
            top_k_scores = torch.cat((top_k_scores, all_top_k_predictions.values), dim=1)
            remaining_k -= 1
            #Setting the top value(s) to 0 so it can be skipped at the next iteration
            for (i,j) in zip(flat_indices_i, flat_indices_j[:,-1].unsqueeze(1)):
                flat_prediction_values[torch.where(flat_prediction_indices == flat_prediction_indices[(i,j)])] = 0 
        return top_k_tokens, top_k_scores

#--------------- DetectorCorrector class ---------------#

class DetectorCorrector(Model):
    def __init__(self, detector, corrector, autoregressive=True):
        super().__init__(detector.verbose or corrector.verbose)
        self.detector = detector
        self.corrector = corrector
        self.autoregressive = autoregressive

    def __str__(self):
        return "DetectorCorrector object :" + "\n" + super().__str__()
    
    #---------- Main functions ----------#

    def normalize_noise(self, rows):
        return self._normalization_loop(rows["input_sentence"])
    
    #---------- Helper functions ----------#
    def _normalization_loop(self, input_sentence):
        noise_indices = self.detector._detect_noise(input_sentence)["noise_indices"]
        if noise_indices.nelement():
            new_input_sentence = input_sentence
            max_iter = noise_indices.shape[0]
            n = 1
            while n <= max_iter and noise_indices.nelement():
                words = new_input_sentence.split()
                # random noisy word selection (TO DO: more refined/complex selection method)
                i = noise_indices[torch.randperm(noise_indices.shape[0])[0]] # Question: should I set a seed?
                masked_input = ' '.join(words[:i] + [self.corrector.tokenizer.mask_token] + words[i+1:])
                inputs = self.corrector.tokenizer(masked_input, return_tensors='pt')
                predictions = self.corrector.model.generate(**inputs, num_beams=self.corrector.topk, num_return_sequences=self.corrector.topk, max_new_tokens=128)
                prediction_sentences = self.corrector.tokenizer.batch_decode(predictions, skip_special_tokens=True)
                # outputs reranking via edit distance
                output_sentences_scores = [ {"sentence" : s, "score" : normalized_edit_distance(s.strip(), input_sentence.strip()) } for s in prediction_sentences ]
                sorted_output_sentences = sorted(output_sentences_scores, key=lambda s : s["score"], reverse=True)
                new_input_sentence = sorted_output_sentences[0]["sentence"]
                noise_indices = self.detector._detect_noise(new_input_sentence)["noise_indices"]
                n += 1

            return {
                    "output_sentences": [ s["sentence"] for s in sorted_output_sentences ],
                    "output_scores": [ s["score"] for s in sorted_output_sentences ],
                    "was_normalized": True,
                    "has_noisy_words": noise_indices.nelement() > 0
            }
        else:
            return {
                "output_sentences": np.array([[]], dtype=str) if self.corrector.aligned else [],
                "output_scores": [],
                "was_normalized": False,
                "has_noisy_words": False
            }
#-----------------------------------------#
#--------------- FUNCTIONS ---------------#
#-----------------------------------------#

#--------------- Detector functions ---------------#

def _binary_noise_labels_by_row(src, ref):
    '''
    example src: [ 'Jst', 'read', 'a', 'tweet', 'lol', 'and', 'l', 'o', 'v', 'e', 'it' ]
    example ref: [ 'just', 'read', 'a', 'tweet', 'laughing out loud', 'and', 'love', '', '', '', 'it' ]
    '''
    labels = []
    for i in range(len(src)):
        if src[i] == ref[i]:
            labels.append(BinaryNoiseLabels.NOT_NOISY.value)
        else:
            labels.append(BinaryNoiseLabels.B_NOISY.value)
    return pd.Series({
        "binary_noise_labels": labels
    })

def _multi_noise_labels_by_row(src, ref):
    '''
    example src: [ 'Jst', 'read', 'a', 'tweet', 'lol', 'and', 'l', 'o', 'v', 'e', 'it' ]
    example ref: [ 'just', 'read', 'a', 'tweet', 'laughing out loud', 'and', 'love', '', '', '', 'it' ]
    '''
    labels = []
    for i in range(len(src)):
        if src[i] == ref[i]:
            labels.append(MultiNoiseLabels.NOT_NOISY.value)
        else:
            pred_i_split_length = len(ref[i].split())
            if pred_i_split_length == 0:
                # inside n to 1
                labels.append(MultiNoiseLabels.I_NOISY.value)
            elif pred_i_split_length == 1:
                # if the next ref is empty
                if (i+1) < len(ref) and len(ref[i+1].split()) == 0:
                    # beginning n to 1
                    labels.append(MultiNoiseLabels.B_NOISY.value)
                else:
                    # 1 to 1
                    labels.append(MultiNoiseLabels.B_NOISY.value)
            else:
                # 1 to n
                labels.append(MultiNoiseLabels.B_NOISY.value)
    return pd.Series({
        "multi_noise_labels": labels
    })

def noise_labels(source_file, reference_file):
    sources = pd.read_json(source_file).rename(columns={"data": "sources"})
    if "index" in sources:
        sources.set_index("index", inplace=True)
    references = pd.read_json(reference_file).rename(columns={"data": "references"})
    if "index" in references:
        references.set_index("index", inplace=True)
    data = pd.concat([sources, references], axis=1)

    data[["binary_noise_labels", "multi_noise_labels"]] = pd.DataFrame(columns=["binary_noise_labels", "multi_noise_labels"])
    data["binary_noise_labels"] = data[["sources", "references"]].apply(lambda x: _binary_noise_labels_by_row(*x), axis=1)
    data["multi_noise_labels"] = data[["sources", "references"]].apply(lambda x: _multi_noise_labels_by_row(*x), axis=1)
    data.reset_index(inplace=True)
    binary_labeled_data = data[["sources", "binary_noise_labels"]].rename(columns={"sources": "text", "binary_noise_labels": "labels"})
    multi_labeled_data = data[["sources", "multi_noise_labels"]].rename(columns={"sources": "text", "multi_noise_labels": "labels"})
    return binary_labeled_data, multi_labeled_data

def _print_labels(inputs, predictions):
    for i in range(predictions.shape[0]):
        word_ids = inputs.word_ids(i)
        word_ids_string = ""
        tokens = inputs.tokens(i)
        tokens_string = ""
        predictions_string = ""
        for j in range(predictions.shape[1]):
            if predictions[i,j] > 0:
                word_ids_string += f" {Fore.RED}" + str(word_ids[j]) if word_ids[j] is not None else "-" + f"{Style.RESET_ALL}"
                tokens_string += f" {Fore.RED}" + str(tokens[j]) + f"{Style.RESET_ALL}"
                predictions_string += f" {Fore.RED}" + BIO_LABELS[predictions[i,j].item()] + f"{Style.RESET_ALL}"
            else:
                word_ids_string += f" {Fore.GREEN}" + str(word_ids[j]) + f"{Style.RESET_ALL}"
                tokens_string += f" {Fore.GREEN}" + str(tokens[j]) + f"{Style.RESET_ALL}" 
                predictions_string += f" {Fore.GREEN}" + BIO_LABELS[predictions[i,j].item()] + f"{Style.RESET_ALL}" 
        print(word_ids_string)
        print(tokens_string)
        print(predictions_string)
        """print("Batch index", i, word_ids_string)
        print("Batch index", i, tokens_string)
        print("Batch index", i, predictions_string)"""

def detect_noise(sources, model, tokenizer, verbose=False):
    inputs = tokenizer(sources, return_tensors="pt", padding=True)
    print(inputs)
    outputs = model(inputs["input_ids"])
    predictions = torch.argmax(outputs.logits, dim=2)
    if verbose:
        _print_labels(inputs, predictions)
    return predictions

#--------------- Corrector functions ---------------#

def normalized_edit_distance(str1, str2):
    return 1 - damerau_levenshtein_distance(str1, str2)/max(len(str1), len(str2))

def init_model_list(model_name_list, topk=5, verbose=False):
    return [ { "name": name, "corrector": Corrector(CorrectorModels[name].value, topk, verbose) } for name in model_name_list]


# old functions

def unmask_batch(models, sources):
    return { model["name"]: model["corrector"].unmask(sources) for model in models } 

def n_step_unmask_batch(models, sources):
    predictions = []
    model_names = []
    for j in range(len(models)):
        if predictions:
            predictions = [ pred["predictions"] for pred in predictions ]
        predictions = models[j]["corrector"].unmask(sources, predictions)
        model_names.append(models[j]["name"])
    return { "___".join(model_names): predictions }

def rank_unmask_batch(models, sources):
    predictions = models[0]["corrector"].unmask(sources)
    ranked_predictions = models[1]["corrector"].rank(predictions) 
    model_names = "___".join([ model["name"] for model in models ])
    return { model_names: ranked_predictions }


#--------------- Output plotting functions ---------------#

def _plot_all(sources, hypotheses, alpha, output_dir):
    plt.rcParams["figure.figsize"] = FIG_SIZE_HORIZ
    models = list(hypotheses)
    for i in range(len(sources)):
        plt.clf()
        x_axis = TWEET_TOKENIZER.tokenize(sources[i])
        for j in range(len(models)):
            y_axis = hypotheses[models[j]][i]["scores"][:,0]
            y_axis_labels = hypotheses[models[j]][i]["predictions"][:,0]
            plt.scatter(x_axis, y_axis, color=_colors(j), marker=_markers(j), label=models[j])
            for n in range(len(y_axis_labels)):
                plt.annotate(y_axis_labels[n],(x_axis[n], y_axis[n]), textcoords="offset points", xytext=(5,0), ha='left')
        
        plt.title("Parallel Unmasking: " + sources[i])
        plt.xlabel("Masked Words")
        plt.ylabel("Score (" + r"$\alpha =$ " + str(alpha) + ")")
        plt.ylim(0,1)
        plt.legend(bbox_to_anchor=(0,1.1,1,0.2), loc="lower left", mode="expand", borderaxespad=0, ncol=2)
        plt.savefig(output_dir + "plot_all_" + str(i) + ".pdf", bbox_inches="tight")
    plt.close('all')

def _plot_each(sources, hypotheses, alpha, output_dir):
    models = list(hypotheses)
    for j in range(len(models)):
        plt.clf()
        fig, axs = plt.subplots(1, len(sources), sharey=True, figsize=FIG_SIZE_HORIZ, squeeze=False)
        fig.suptitle("Parallel Unmasking (" + models[j] + "): ")
        fig.supxlabel("Masked Words")
        fig.supylabel("Predictions (" + r"$\alpha =$ " + str(alpha) + ")")
        for i in range(len(sources)):
            x_axis = TWEET_TOKENIZER.tokenize(sources[i])
            y_axis = hypotheses[models[j]][i]["scores"].transpose()
            y_axis_labels = hypotheses[models[j]][i]["predictions"].transpose()
            _ = sns.heatmap(y_axis, annot=y_axis_labels, fmt='', linewidths=.5, cmap="YlGnBu", ax=axs[0,i], vmin=0, vmax=1)
            axs[0,i].set(title=sources[i])
            axs[0,i].set(xticklabels=x_axis)
            axs[0,i].set(yticklabels=['Top ' + str(k+1) for k in range(y_axis.shape[0])])
        fig.tight_layout(pad=1.5)
        plt.savefig(output_dir + "plot_each_" + str(j) + ".pdf")
    plt.close('all')

def _plot_each_alpha(sources, hypotheses, output_dir):
    alphas = sorted(list(hypotheses))
    models = list(hypotheses[alphas[0]])
    for j in range(len(models)):
        plt.clf()
        fig, axs = plt.subplots(len(sources), 1, figsize=FIG_SIZE_VERTIC, squeeze=False)
        fig.suptitle("Parallel Unmasking (" + models[j] + "): ")
        fig.supxlabel("alpha")
        fig.supylabel("Score: " + r"$(1-\alpha)$ softmax + $\alpha$ edit_distance_score")
        for i in range(len(sources)):
            for k in range(len(TWEET_TOKENIZER.tokenize(sources[i]))):
                y_axis = [ hypotheses[alpha][models[j]][i]["scores"][k,0] for alpha in alphas ]
                y_axis_labels = [ hypotheses[alpha][models[j]][i]["predictions"][k,0] for alpha in alphas ]
                axs[i,0].plot(alphas, y_axis, color=_colors(k), marker=_markers(k))
                for n in range(len(y_axis_labels)):
                    axs[i,0].annotate(y_axis_labels[n],(alphas[n], y_axis[n]), textcoords="offset points", xytext=(5,0), ha='left')
            axs[i,0].set(title=sources[i])
            #axs[i,0].set(xticklabels=alphas)
            axs[i,0].set(ylim=[0,1])
        fig.tight_layout(pad=1.5)
        plt.savefig(output_dir + "plot_each_alpha_" + str(j) + ".pdf")
    plt.close('all')

def _plot_scores_each_alpha(scores, data_params, output_dir, zoom, grayscale=False):
    alphas = sorted(list(scores))
    models = list(scores[alphas[0]])
    metrics = list(scores[alphas[0]][models[0]])
    plt.clf()
    fig, axs = plt.subplots(len(metrics), 1, figsize=FIG_SIZE_VERTIC, squeeze=False)
    fig.suptitle("Parallel Unmasking (" + data_params + "): ")
    fig.supxlabel("alpha")
    fig.supylabel("Score: " + r"$(1-\alpha)$ softmax + $\alpha$ edit_distance_score")
    for i in range(len(metrics)):
        baseline = scores[alphas[0]][models[0]][metrics[i]]
        y_baseline = baseline if not zoom else 0
        axs[i,0].axhline(y = y_baseline, color =_colors(0, len(models), grayscale), linestyle = "dashed", label = "Identité")
        axs[i,0].annotate(metrics[i].upper() + "=" + _format_float(baseline), (alphas[-1], y_baseline))
        for k in range(1, len(models)):
            y_axis = [ scores[alpha][models[k]][metrics[i]] - (baseline if zoom else 0) for alpha in alphas ]
            axs[i,0].plot(alphas, y_axis, color=_colors(k, len(models), grayscale), marker=_markers(k), label=models[k])
        axs[i,0].set(title=metrics[i] + (" $\Delta$" if zoom else ""))
        if not zoom:
            axs[i,0].set(ylim=[0,100])
        else:
            axs[i,0].minorticks_on()
    fig.tight_layout(pad=1.5)
    handles, labels = axs[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=2)
    plt.savefig(os.path.join(output_dir, "plot_scores_each_alpha.pdf"))
    plt.close('all')

def _plot_score_each_alpha(scores, data_params, output_dir, metric="sacrebleu", zoom=False, lang="en_US", grayscale=False, fig=None, ax=None):
    alphas = sorted(list(scores))
    models = list(scores[alphas[0]])
    models = models[:1] + sorted(models[1:])
    if CorrectorModels.BART.name in models:
        models.remove(CorrectorModels.BART.name)
    if CorrectorModels.SPANBERT.name in models:
        models.remove(CorrectorModels.SPANBERT.name)
    locale.setlocale(locale.LC_NUMERIC, lang)
    plt.rcdefaults()
    plt.rcParams['axes.formatter.use_locale'] = True
    if not fig or not ax:
        plt.clf()
        fig, ax = plt.subplots()
    baseline = scores[alphas[0]][models[0]][metric]    
    y_baseline = baseline if not zoom else 0
    
    if metric not in ["fscore", "precision"] : # no baseline since there are no positive predictions (normalisations)
        ax.axhline(y = y_baseline, color =_colors(0, len(models), grayscale), linestyle = "dashed", label = "Identity" if lang == "en_US" else "Identité")
        if metric == "sacrebleu":
            ax.text(8, y_baseline + 0.025, _metrics_labels(metric, lang) + "=" + _format_float(baseline, lang), fontsize=12)
        elif metric == "comet":
            ax.text(7.75, y_baseline + 0.05, _metrics_labels(metric, lang) + "=" + _format_float(baseline, lang), fontsize=12)
        elif metric == "accuracy":
            ax.text(3, y_baseline + 0.05, _metrics_labels(metric, lang) + "=" + _format_float(baseline, lang), fontsize=12)
        elif metric:
            ax.text(3, y_baseline + 0.2, _metrics_labels(metric, lang) + "=" + _format_float(baseline, lang), fontsize=12)
        
    for k in range(1, len(models)):
        y_axis = [ scores[alpha][models[k]][metric] - (baseline if zoom else 0) for alpha in alphas ]
        ax.plot(alphas, y_axis, color=_colors(k, len(models), grayscale), marker=_markers(k), label=models[k])
    ax.set_ylabel(_metrics_names(metric, lang) + (" $\Delta$" if zoom else ""), fontsize=16)
    ax.set_xlabel("alpha", fontsize=16)
    if lang == "fr_FR":
        ax.set_xticks(alphas, [ alpha.replace('.', ',') for alpha in alphas])
    if not zoom:
        ax.set(ylim=[0,100])
    else:
        ax.minorticks_on()
    # increase the font size of the y-axis labels
    for t in ax.yaxis.get_ticklabels():
        t.set_fontsize(10)
    # increase the font size of the x-axis labels
    for t in ax.xaxis.get_ticklabels():
        t.set_fontsize(11)
    #fig.tight_layout(pad=1.5)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), fontsize=12)
    #plt.savefig(os.path.join(output_dir, "plot_" + metric + "_each_alpha.pdf"))
    #plt.close('all')
    #return fig, ax

def plot_all(sources, hypotheses, alpha, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print("Plotting comparison of top 1 predictions of all models...")
    _plot_all(sources, hypotheses[str(alpha)], alpha, output_dir)
    print("Plotting top k predictions of each model...")
    _plot_each(sources, hypotheses[str(alpha)], alpha, output_dir)
    print("Figures saved in " + output_dir)

def plot_all_by_alpha(sources, hypotheses, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print("Plotting top 1 predictions of each model by alpha...")
    _plot_each_alpha(sources, hypotheses, output_dir)
    print("Figures saved in " + output_dir)

def plot_scores_by_alpha(scores, data_params, output_dir, zoom=False, metric="", lang="en_US", grayscale=False):
    os.makedirs(output_dir, exist_ok=True)
    print("Plotting scores of each model by alpha...")
    if metric:
        _plot_score_each_alpha(scores, data_params, output_dir, metric, zoom, lang, grayscale)
    else:
        _plot_scores_each_alpha(scores, data_params, output_dir, zoom, grayscale)
    print("Figures saved in " + output_dir) 

#--------------- Output generation functions ---------------#

def _write_each(hypotheses, data_params, output_dir):
    models = list(hypotheses)
    for j in range(len(models)):
        file_path = output_dir + models[j] + "." + data_params + ".norm"
        with open(file_path, "w") as f:
            for output in hypotheses[models[j]]:
                f.write(output["top_output_sentence"] + "\n")

def write_all(hypotheses, alpha, data_params, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print("Writing model predictions sentences for each model...")
    _write_each(hypotheses[str(alpha)], data_params, output_dir)
    print("Files saved in " + output_dir)

def write_sentences(dataset, file_path, aligned=False):
    if aligned:
        dataset.to_json(file_path, orient='records')
    else:
        with open(file_path, "w") as f:
            for rows in dataset:
                f.write(rows["top_output_sentence"] + "\n")

def generate(alpha, models, sources, hypotheses):
    for model in models:
        model["corrector"].alpha = alpha
    print("Generating mask predictions with alpha = " + str(alpha) + "...")
    hypotheses[str(alpha)] = unmask_batch(models, sources)

def _confusion_matrix_by_row(src, ref, pred):
    '''
    example src: [ 'Jst', 'read', 'a', 'tweet', 'lol', 'and', 'l', 'o', 'v', 'e', 'it' ]
    example ref: [ 'just', 'read', 'a', 'tweet', 'laughing out loud', 'and', 'love', '', '', '', 'it' ]
    '''

    tn = tp = fn = fp = 0
    for (s, r, p) in zip(src, ref, pred):
        tn += (s == r) and (r == p)
        fp += (s == r) and (r != p)
        fn += (s != r) and (r != p)
        tp += (s != r) and (r == p)
    return pd.Series({
        "TN": tn,
        "TP": tp,
        "FN": fn,
        "FP": fp
    })

def _whitespace_join_by_row(src, ref, pred):
    return pd.Series({
        "joined_sources": ' '.join(src),
        "joined_references": ' '.join(ref),
        "joined_predictions": ' '.join(pred),
    })

def scorer(source_file, reference_file, prediction_file, metrics=[], aligned=False, baseline=False):
    scores = {}
    
    # Metrics applied to aligned predictions
    if aligned:
        sources = pd.read_json(source_file)[["data"]].rename(columns={"data": "sources"})
        references = pd.read_json(reference_file)[["data"]].rename(columns={"data": "references"})
        # if baseline:
        #     predictions = pd.read_json(prediction_file)[["data"]].rename(columns={"data": "predictions"})
        # else:
        try:
            predictions = load_dataset("json", data_files=prediction_file)["train"].to_pandas()[["top_output_sentence"]].rename(columns={"top_output_sentence": "predictions"})
        except:
            predictions = pd.read_json(prediction_file)[["data"]].rename(columns={"data": "predictions"})
        data = pd.concat([sources, references, predictions], axis=1)

        data[["TN", "TP", "FN", "FP"]] = pd.DataFrame(columns=["TN", "TP", "FN", "FP"], dtype='Int64').fillna(0)
        data[["TN", "TP", "FN", "FP"]] = data[["sources", "references", "predictions"]].apply(lambda x: _confusion_matrix_by_row(*x), axis=1)
        confusion_matrix = data[["TN", "TP", "FN", "FP"]].sum()
        
        scores["accuracy"] = (confusion_matrix["TP"] + confusion_matrix["TN"]) / confusion_matrix.sum() * 100
        scores["precision"] = confusion_matrix["TP"] / (confusion_matrix["TP"] + confusion_matrix["FP"]) * 100
        scores["precision"] = np.nan_to_num(scores["precision"])
        scores["recall"] = confusion_matrix["TP"] / (confusion_matrix["TP"] + confusion_matrix["FN"]) * 100
        scores["recall"] = np.nan_to_num(scores["recall"])
        scores["fscore"] = 2 * scores["precision"] * scores["recall"] / (scores["precision"] + scores["recall"])
        scores["fscore"] = np.nan_to_num(scores["fscore"])
        scores["err"] = (confusion_matrix["TP"] - confusion_matrix["FP"]) / (confusion_matrix["TP"] + confusion_matrix["FN"]) * 100
        
        data[["joined_sources", "joined_references", "joined_predictions"]] = data[["sources", "references", "predictions"]].apply(lambda x: _whitespace_join_by_row(*x), axis=1)
        sacrebleu = evaluate.load("sacrebleu")
        scores["sacrebleu"] = sacrebleu.compute(predictions=data["joined_predictions"], references=data["joined_references"])["score"]
        comet = evaluate.load("comet", cache_dir=None)
        scores["comet"] = comet.compute(predictions=data["joined_predictions"], references=data["joined_references"], sources=data["joined_sources"])["mean_score"] * 100

    # Metrics applied directly to the predictions
    else:
        data = load_dataset('text', data_files={ "sources": source_file, "predictions": prediction_file, "references": reference_file })

        if "sacrebleu" in metrics:
            sacrebleu = evaluate.load("sacrebleu")
            scores["sacrebleu"] = sacrebleu.compute(predictions=data["predictions"]["text"], references=data["references"]["text"])["score"]
        if "comet" in metrics:
            comet = evaluate.load("comet")
            scores["comet"] = comet.compute(predictions=data["predictions"]["text"], references=data["references"]["text"], sources=data["sources"]["text"])["mean_score"] * 100
        if "ter" in metrics:
            ter = evaluate.load("ter")
            scores["ter"] = ter.compute(predictions=data["predictions"]["text"], references=data["references"]["text"])["score"]
        if "wer" in metrics:
            wer = evaluate.load("wer")
            scores["wer"] = wer.compute(predictions=data["predictions"]["text"], references=data["references"]["text"]) * 100
    
    return scores

#--------------- Stats functions ---------------#

def _number_of_norms_by_row(src, pred):
    '''
    example src: [ 'Jst', 'read', 'a', 'tweet', 'lol', 'and', 'l', 'o', 'v', 'e', 'it' ]
    example pred: [ 'just', 'read', 'a', 'tweet', 'laughing out loud', 'and', 'love', '', '', '', 'it' ]
    '''

    nb_0 = nb_1_1 = nb_1_n = nb_n_1 = 0
    for i in range(len(src)):
        if src[i] == pred[i]:
            nb_0 += 1
        else:
            pred_i_split_length = len(pred[i].split())
            if pred_i_split_length == 0:
                pass
            elif pred_i_split_length == 1:
                # if the next pred is empty
                if (i+1) < len(pred) and len(pred[i+1].split()) == 0:
                    nb_n_1 += 1
                else:
                    nb_1_1 += 1
            else:
                nb_1_n += 1
    return pd.Series({
        "NB_O": nb_0,
        "NB_1_1": nb_1_1,
        "NB_1_N": nb_1_n,
        "NB_N_1": nb_n_1
    })

def stats(source_file, prediction_file, aligned=True, baseline=False):
    stats = {}

    if aligned:
        sources = pd.read_json(source_file)[["data"]].rename(columns={"data": "sources"})
        try:
            predictions = load_dataset("json", data_files=prediction_file)["train"].to_pandas()[["top_output_sentence"]].rename(columns={"top_output_sentence": "predictions"})
        except:
            predictions = pd.read_json(prediction_file)[["data"]].rename(columns={"data": "predictions"})
        data = pd.concat([sources, predictions], axis=1)

        data[["NB_0", "NB_1_1", "NB_1_N", "NB_N_1"]] = pd.DataFrame(columns=["NB_0", "NB_1_1", "NB_1_N", "NB_N_1"], dtype='Int64').fillna(0)
        data[["NB_0", "NB_1_1", "NB_1_N", "NB_N_1"]] = data[["sources", "predictions"]].apply(lambda x: _number_of_norms_by_row(*x), axis=1)
        number_of_norms = data[["NB_0", "NB_1_1", "NB_1_N", "NB_N_1"]].sum()
        total = number_of_norms.sum()
        total_normed = number_of_norms[["NB_1_1", "NB_1_N", "NB_N_1"]].sum()

        stats["same"] = number_of_norms["NB_0"] / total * 100
        stats["normed"] = 100 - stats["same"]
        
        stats["normed_1_1_relative"] = (number_of_norms["NB_1_1"] / total_normed * 100) if total_normed != 0 else 0.0
        stats["normed_1_n_relative"] = (number_of_norms["NB_1_N"] / total_normed * 100) if total_normed != 0 else 0.0
        stats["normed_n_1_relative"] = (number_of_norms["NB_N_1"] / total_normed * 100) if total_normed != 0 else 0.0

        stats["normed_1_1_all"] = number_of_norms["NB_1_1"] / total * 100
        stats["normed_1_n_all"] = number_of_norms["NB_1_N"] / total * 100
        stats["normed_n_1_all"] = number_of_norms["NB_N_1"] / total * 100
            
    return stats

#--------------- Detector Metrics functions ---------------#

def _binary_confusion_matrix_by_row(ref, pred):
    '''
    example: "see u 2morrow"
    example src labels: [ 0, O, 1 ]
    example ref labels: [ 0, 1, 1 ]
    '''
    tn = tp = fn = fp = 0
    for (r, p) in zip(ref, pred):
        tn += (not p and not r)
        fp += (p and not r)
        fn += (not p and r)
        tp += (p and r)
    return pd.Series({
        "TN": tn,
        "TP": tp,
        "FN": fn,
        "FP": fp
    })

def detector_metrics(gold_labels_file, prediction_file):
    gold_labels = load_dataset("json", data_files=gold_labels_file)["train"].to_pandas()[["labels"]].rename(columns={"labels": "gold_labels"})
    prediction_labels = load_dataset("json", data_files=prediction_file)["train"].to_pandas()[["noise_labels"]].rename(columns={"noise_labels": "prediction_labels"})

    labels = pd.concat([gold_labels, prediction_labels], axis=1)
    labels[["TN", "TP", "FN", "FP"]] = pd.DataFrame(columns=["TN", "TP", "FN", "FP"], dtype='Int64').fillna(0)
    labels[["TN", "TP", "FN", "FP"]] = labels[["gold_labels", "prediction_labels"]].apply(lambda x: _binary_confusion_matrix_by_row(*x), axis=1)
    labels_confusion_matrix = labels[["TN", "TP", "FN", "FP"]].sum()
    
    label_scores = {}
    label_scores["accuracy"] = (labels_confusion_matrix["TP"] + labels_confusion_matrix["TN"]) / labels_confusion_matrix.sum() * 100
    label_scores["precision"] = labels_confusion_matrix["TP"] / (labels_confusion_matrix["TP"] + labels_confusion_matrix["FP"]) * 100
    label_scores["recall"] = labels_confusion_matrix["TP"] / (labels_confusion_matrix["TP"] + labels_confusion_matrix["FN"]) * 100
    label_scores["fscore"] = 2 * label_scores["precision"] * label_scores["recall"] / (label_scores["precision"] + label_scores["recall"])

    return label_scores


#--------------- Alignment functions ---------------#

def _index_alignments_by_row(src, pred):
    '''
    example src: [ 'Jst', 'read', 'a', 'tweet', 'lol', 'and', 'l', 'o', 'v', 'e', 'it' ]
    example pred: [ 'just', 'read', 'a', 'tweet', 'laughing out loud', 'and', 'love', '', '', '', 'it' ]
    '''
    pairs = []
    j = 0
    for i in range(len(src)):
        pred_i_split_length = len(pred[i].split())
        if pred_i_split_length <= 1:
            pairs.append((i,j))
            # if the next pred is not empty
            if not( (i+1) < len(pred) and len(pred[i+1].split() ) == 0):
                j += 1
        else:
            for k in range(pred_i_split_length):
                pairs.append((i, i + k))
            j = i + k + 1
    return pd.Series({
        "pairs": ' '.join(map(lambda p: str(p[0]) + '-' + str(p[1]), pairs))
    })

def index_alignments(source_file, prediction_file):
    sources = pd.read_json(source_file).rename(columns={ "data": "sources" })
    if "index" in sources:
        sources.set_index("index", inplace=True)
    predictions = pd.read_json(prediction_file).rename(columns={ "data": "predictions" })
    if "index" in predictions:
        predictions.set_index("index", inplace=True)
    data = pd.concat([sources, predictions], axis=1)

    data["pairs"] = pd.DataFrame(columns=["pairs"])
    data["pairs"] = data[["sources", "predictions"]].apply(lambda x: _index_alignments_by_row(*x), axis=1)

    return data["pairs"]

def _index_alignments_systran_by_row(aligner, src, pred):
    pairs = aligner.align(src.split(), pred.split())
    return pd.Series({
        "pairs": ' '.join(map(lambda p: str(p[0]) + '-' + str(p[1]), pairs["alignments"]))
    })

def index_alignments_systran(aligner, input_file):
    data = pd.read_csv(input_file, header=None, names=["sources", "predictions"], delimiter="\|\|\|")
    data["pairs"] = pd.DataFrame(columns=["pairs"])
    data["pairs"] = data[["sources", "predictions"]].apply(lambda x: _index_alignments_systran_by_row(aligner, *x), axis=1)
    return data["pairs"]

def _index_alignments_tuples_by_row(pairs_string):
    return pd.Series({
        "pairs_list": list(map(lambda p: tuple(map(int, p.split('-'))), pairs_string.split()))
    })

def index_alignments_tuples(alignment_pairs_file):
    data = pd.read_csv(alignment_pairs_file, header=None, names=["pairs"])

    data["pairs_list"] = pd.DataFrame(columns=["pairs_list"])
    data["pairs_list"] = data[["pairs"]].apply(lambda x: _index_alignments_tuples_by_row(*x), axis=1)

    return data["pairs_list"]

def _aer_by_row(ref, pred):
    ref_align = Alignment(ref)
    pred_align = Alignment(pred)
    aer = alignment_error_rate(ref_align, pred_align)
    return pd.Series({
        "aer": aer
    })

def aer(reference_file, prediction_file):
    data = pd.DataFrame(columns=["reference_pairs", "prediction_pairs"])
    data["reference_pairs"] = index_alignments_tuples(reference_file)
    data["prediction_pairs"] = index_alignments_tuples(prediction_file)

    data["aer"] = pd.DataFrame(columns=["aer"])
    data["aer"] = data[["reference_pairs", "prediction_pairs"]].apply(lambda x: _aer_by_row(*x), axis=1)

    return data["aer"].mean() * 100
    
#--------------- Plot XSIM functions ---------------#

ONE_TO_MANY = "o2m"
MANY_TO_ONE = "m2o"
MANY_TO_MANY = "m2m"
ENGLISH = "eng_Latn"
MULTI_LANGS = [
    "eng_Latn", 
    "fra_Latn", 
    "deu_Latn", 
    "spa_Latn", 
    "rus_Cyrl", 
    "arb_Arab", 
    "jpn_Jpan", 
    "kor_Hang", 
    "hin_Deva", 
    "swh_Latn"
]
NOISY_LANGS = [
    "eng_Latn",
    "eng_abr1_Latn",
    "eng_abr2_Latn",
    "eng_abr3_Latn",
    "eng_fing_Latn",
    "eng_case_Latn",
    "eng_homo_Latn",
    "eng_cont_Latn",
    "eng_dysl_Latn",
    "eng_leet_Latn",
    "eng_spel_Latn",
    "eng_slng_Latn",
    "eng_week_Latn",
    "eng_spac_Latn"
]
MULTI_LANG_SET = "multi"
NOISY_LANG_SET = "noisy"

def xsim_nway_heatmap(lang_set, input_dir, output_dir, pdf=False):
    extension = ".pdf" if pdf else ".png"
    direction = MANY_TO_MANY
    input_file_name = '_'.join([lang_set, direction, "error_matrix.csv"])
    output_file_name = '_'.join([lang_set, direction, "xsim_heatmap" + extension])
    error_matrix = pd.read_csv(os.path.join(input_dir, input_file_name), index_col=0)[:-1]
    plt.clf()
    fig, ax = plt.subplots()
    sns.heatmap(error_matrix, cmap="YlGnBu", ax=ax)
    labels = [ lang[:-5] for lang in error_matrix.index ]
    ax.set(xticklabels=labels)
    ax.set(yticklabels=labels)
    plt.xticks(rotation = -45)
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, output_file_name))
    plt.close("all")

def xsim_2way_plot(pivot_langs, lang_set, input_dir, output_dir, pdf=False):
    extension = ".pdf" if pdf else ".png"
    for direction in [ ONE_TO_MANY, MANY_TO_ONE ]:
        plt.clf()
        fig, _ = plt.subplots()
        for (i, pivot_lang) in enumerate(pivot_langs):
            input_file_name = '_'.join([pivot_lang, lang_set, direction, "error_matrix.csv"])
            error_matrix = pd.read_csv(os.path.join(input_dir, input_file_name))[:-1]
            error_matrix["src"] = error_matrix["src-tgt"].map(lambda x: x.split('-')[0])
            error_matrix["tgt"] = error_matrix["src-tgt"].map(lambda x: x.split('-')[-1])
            if pivot_lang == ENGLISH:
                error_matrix = error_matrix.append({"src": ENGLISH, "tgt": ENGLISH, "xsim":0.0}, ignore_index=True)
            if direction == ONE_TO_MANY:
                error_matrix.set_index("tgt", inplace=True)
                error_matrix.sort_index(inplace=True)
                label = pivot_lang[:-5]+"-xx"
            else:
                error_matrix.set_index("src", inplace=True)
                error_matrix.sort_index(inplace=True)
                label = "xx-"+pivot_lang[:-5]
            plt.plot(error_matrix["xsim"], label=label, color=_colors(i))
            plt.xticks(rotation = -45)
            plt.ylabel("xSIM (%)")
            plt.legend(bbox_to_anchor=(0,1.01,1,0.2), loc="lower left", mode="expand", borderaxespad=0, ncol=3)
            fig.tight_layout()
        output_file_name = '_'.join([lang_set, direction, "xsim_plot" + extension])
        plt.savefig(os.path.join(output_dir, output_file_name))
        plt.close("all")

def xsim_2way_distribution_plots(pivot_langs, lang_set, input_dir, output_dir, pdf=False):
    extension = ".pdf" if pdf else ".png"
    for direction in [ ONE_TO_MANY, MANY_TO_ONE ]:
        error_matrices = pd.DataFrame()
        for (i, pivot_lang) in enumerate(pivot_langs):
            input_file_name = '_'.join([pivot_lang, lang_set, direction, "error_matrix.csv"])
            error_matrix = pd.read_csv(os.path.join(input_dir, input_file_name))[:-1]
            if pivot_lang == ENGLISH:
                error_matrix = error_matrix.append({"src": ENGLISH, "tgt": ENGLISH, "xsim":0.0}, ignore_index=True)
            if direction == ONE_TO_MANY:
                label = pivot_lang[:-5]+"-xx"
            else:
                label = "xx-"+pivot_lang[:-5]
            error_matrices[label] = error_matrix["xsim"]
        # boxplot
        plt.clf()
        fig, ax = plt.subplots()
        error_matrices.plot.box(ax=ax)
        plt.xticks(rotation = -45)
        plt.ylabel("xSIM (%)")
        fig.tight_layout()
        output_file_name = '_'.join([lang_set, direction, "xsim_boxplot" + extension])
        plt.savefig(os.path.join(output_dir, output_file_name))
        # density
        plt.clf()
        fig, ax = plt.subplots()
        error_matrices.plot.density(ax=ax, colormap='tab20', legend=True)
        ax.set_xlabel("xSIM (%)")
        fig.tight_layout()
        output_file_name = '_'.join([lang_set, direction, "xsim_density" + extension])
        plt.savefig(os.path.join(output_dir, output_file_name))
        plt.close("all")

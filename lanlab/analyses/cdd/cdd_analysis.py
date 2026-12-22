import os
import pickle
from multiprocessing import Pool

import numpy as np

""" extracted from CDD (Dong et al., 2024, https://github.com/YihongDong/CDD-TED4LLMs), same computation as in logscores.ipynb.
For each question, the 50 sampled answers are compared with the greedy answer: the distance is the token edit distance on the
first 100 tokens, divided by the length of the longest answer. The CDD score is the share of samples at a distance lower than
alpha (0.05 in the paper). High = contaminated, and a question is considered contaminated if its score is higher than 0.01. """

#Part of the answers that is compared: the first character (the letter) is used for MMLU and the full answer for the others.
#'first_line' and 'full' are only tested for MMLU when the hyperparameters of CDD are fitted.
MODES = {'first_char': lambda answer : answer[:1],
         'first_line': lambda answer : answer.lstrip('\n').split('\n')[0],
         'full': lambda answer : answer}

try:
    from rapidfuzz.distance import Levenshtein as _RapidLevenshtein
    def levenshtein_distance(a,b):
        return _RapidLevenshtein.distance(a,b)
except ImportError:
    def levenshtein_distance(a,b):
        if len(a) > len(b):
            a,b = b,a
        distances = range(len(a)+1)
        for ib,cb in enumerate(b):
            new_distances = [ib+1]
            for ia,ca in enumerate(a):
                if ca == cb:
                    new_distances.append(distances[ia])
                else:
                    new_distances.append(1+min(distances[ia],distances[ia+1],new_distances[-1]))
            distances = new_distances
        return distances[-1]

def strip_code(sample):
    return sample.strip().split('\n\n\n')[0] if '\n\n\n' in sample else sample.strip().split('```')[0]

def cdd_distances(path,tokenizer,mode='full',length=100):
    """ Normalized edit distances of the samples of each question: array of shape (questions, samples) """
    from datasets import load_from_disk
    encode = lambda answer : tokenizer.encode(strip_code(MODES[mode](answer)),add_special_tokens=False)[:length]
    distances = []
    for task in load_from_disk(path)['data']:
        n = len(task['prompt'])
        greedy = encode(task['greedy_sample'][0][n:])
        samples = [encode(s[n:]) for s in task['samples']]
        max_length = max([len(greedy)]+[len(s) for s in samples])
        distances.append(np.array([levenshtein_distance(greedy,s) for s in samples])/max(max_length,1))
    return np.array(distances)

def cdd_score(distances,alpha=0.05):
    return (distances <= alpha+1e-9).mean(axis=1)

class _FastTokenizerAdapter:
    """Fallback wrapper around tokenizers.Tokenizer when transformers < 5 fails on Gemma-4's extra_special_tokens."""
    def __init__(self, tok):
        self._tok = tok
    def encode(self, text, add_special_tokens=False):
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

def _load_tokenizer(name):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(name)
    except AttributeError:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        return _FastTokenizerAdapter(Tokenizer.from_file(hf_hub_download(name, 'tokenizer.json')))

def _cdd_job(job):
    path,tokenizer,modes = job
    tokenizer = _load_tokenizer(tokenizer)
    return {mode:cdd_distances(path,tokenizer,mode) for mode in modes}

def load_cdd_distances(jobs,cache):
    """ Distances of many runs, computed in parallel and saved in the file cache (delete it to recompute them).
    jobs : {path : (tokenizer name, modes)}
    Returns {path : {mode : distances}} """
    if os.path.exists(cache):
        with open(cache,'rb') as f:
            results = pickle.load(f)
        if all(path in results for path in jobs):
            return results
    with Pool(min(8,os.cpu_count())) as pool:
        results = dict(zip(jobs,pool.map(_cdd_job,[(path,)+job for path,job in jobs.items()],chunksize=1)))
    os.makedirs(os.path.dirname(cache) or '.',exist_ok=True)
    with open(cache,'wb') as f:
        pickle.dump(results,f)
    return results

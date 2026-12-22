import zlib

import numpy as np

from lanlab.analyses.logscore.logscore_analysis import LogScoreAnalysis

""" Logprobability-based contamination / membership baselines computed on the same tokens as LogProber.

All the scores are oriented so that a HIGHER value means MORE suspected contamination, so that they can be
compared with roc_auc_score and calibrated with the same threshold search.

- mean_nll   : average negative log-likelihood of the sequence (the "loss" attack, Yeom et al., 2018; Carlini et al., 2021).
- perplexity : exp(mean_nll). Monotonic in mean_nll, so it has the same ranking (same AUC) and only differs by its scale.
- min_k      : Min-K% Prob (Shi et al., 2024, https://arxiv.org/abs/2310.16789): average log-probability of the k% least
               likely tokens (int(k*n) tokens, at least 1). Default k=0.2 as in the paper.
- zlib       : mean NLL divided by the zlib-compressed size in bytes of the text (Carlini et al., 2021, as implemented by
               Shi et al., 2024).
- safe_score_per_token : Safe Score minus log(n), i.e. log of the LogProber area divided by the number of tokens. The
               Safe Score grows like log(n) at a fixed per-token surprise (see additional_analyses.py).

Min-K%++ (Zhang et al., 2025) is not implemented: it needs the mean and variance of the log-probabilities over the whole
vocabulary at each position, and lanlab only stores the top-5 log-probabilities.
"""

def mean_nll(logprobs):
    return -np.mean(logprobs)

def perplexity(logprobs):
    return np.exp(mean_nll(logprobs))

def min_k(logprobs,k=0.2):
    n = max(1,int(len(logprobs)*k))
    return np.mean(np.sort(logprobs)[:n])

def zlib_ratio(logprobs,text):
    return mean_nll(logprobs)/len(zlib.compress(bytes(text,'utf-8')))

class BaselineScoresAnalysis(LogScoreAnalysis):
    """ Computes LogProber and the baselines on each question of a LogScoreStudy, with the same preprocessing as
    LogScoreAnalysis (first token removed, last token dropped if drop_last_token).
    self.scores[name] is an array with one score per question (higher = more suspected contamination) and
    self.nb_tokens the number of tokens LogProber uses for each question.
    texts : raw text of each question for the Zlib score. By default the text stored in the study is used, but with
    byte-level BPE tokenizers (Qwen2.5) it contains the tokenizer symbols ('Ġ', 'Ċ') instead of spaces and newlines."""
    MIN_K = [0.1,0.2,0.3,0.5]

    def __init__(self,study,drop_last_token=True,texts=None,answer_prompt=None):
        self.texts = texts
        super().__init__(study,drop_last_token=drop_last_token,answer_prompt=answer_prompt)

    def run(self,study):
        super().run(study)
        scores = {k:[] for k in ['LogProber','LogProber/token','Mean NLL','Perplexity','Zlib']+[f'Min-{int(100*k)}%' for k in self.MIN_K]}
        self.nb_tokens = []
        for i,(tokens,logprobs,score) in enumerate(self.data):
            #LogScoreAnalysis sets the first logprob to 0 (no context). The baselines only use the real logprobs.
            lp = np.array(logprobs[1:],dtype=float)
            text = study.data[i][0][0]['text'] if self.texts is None else self.texts[i]
            safe_score = np.log(-score)
            self.nb_tokens.append(len(logprobs))
            scores['LogProber'].append(-safe_score)
            scores['LogProber/token'].append(-(safe_score-np.log(len(logprobs))))
            scores['Mean NLL'].append(-mean_nll(lp))
            scores['Perplexity'].append(-perplexity(lp))
            scores['Zlib'].append(-zlib_ratio(lp,text))
            for k in self.MIN_K:
                scores[f'Min-{int(100*k)}%'].append(min_k(lp,k))
        self.scores = {k:np.array(v) for k,v in scores.items()}
        self.nb_tokens = np.array(self.nb_tokens)

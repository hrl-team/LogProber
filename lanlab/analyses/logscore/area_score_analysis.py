import numpy as np

from lanlab.analyses.analysis import Analysis
from lanlab.analyses.logscore.logscore_analysis import BOS_TOKENS, answer_prompt_start

def entropy_top5(top_logp):
    """ Entropy and variance of the surprise at one position, from its top-5 log-probabilities.
    The probability mass below the top-5 is treated as a single event with the surprise of the fifth token. """
    logp = np.sort(np.array(list(top_logp.values()),dtype=float))[::-1]
    p = np.exp(logp)
    r = max(1-p.sum(),0)
    H = -(p*logp).sum() - r*logp[-1]
    V = (p*(-logp-H)**2).sum() + r*(-logp[-1]-H)**2
    return H,V

def area_score(s,H):
    """ Safe Score: mean excess surprise (s_t - H_t) in nats per scored token. """
    return (s-H).mean()

def top_mean(x,k=0.2):
    """ Mean of the k% largest values (most surprising tokens). """
    return np.sort(x)[::-1][:max(1,int(np.ceil(k*len(x))))].mean()

def normalized_surprise(s,H,V):
    """ (s - H) / sigma, used by Min-K%++ and Safe + NormAC. """
    return (s-H)/np.sqrt(np.maximum(V,1e-4))

def all_scores(s,H,V):
    """ Scores of a question from the surprise, entropy and variance of its tokens (low = contaminated).
    - Safe Score : mean(s_t - H_t) in nats per scored token
    - Mean NLL   : mean surprise (perplexity = exp(Mean NLL) has the same ranking)
    - Min-K%     : mean surprise of the 20% most surprising tokens (Shi et al., 2024)
    - Min-K%++   : same with the normalized surprise (Zhang et al., 2025) """
    return {'Safe Score':area_score(s,H),
            'Mean NLL':s.mean(),
            'Min-K%':top_mean(s),
            'Min-K%++':top_mean(normalized_surprise(s,H,V))}

# Newline/space/special tokens (Llama 1, byte-level BPE) stripped when strip_newline=True
NEWLINE_TOKENS = ['<0x0A>','\n','Ċ']

class AreaScoreAnalysis(Analysis):
    """ Computes the Safe Score (and likelihood baselines) of each question in a LogScoreStudy.
    strip_newline : remove trailing newline tokens at the end of the question (used with drop_last_token=False for CRT).

    self.data[i] = (tokens, surprises, entropies, variances, safe_score) of question i (one value per scored token).
    self.scores[name] = array with one value per question, for each score in all_scores (low = contaminated). """
    def __init__(self,study,drop_last_token=True,drop_n_first_tokens=2,answer_prompt=None,strip_newline=False):
        self.data = []
        self.strip_newline = strip_newline
        self.drop_last_token = drop_last_token
        self.drop_n_first_tokens = drop_n_first_tokens
        self.answer_prompt = answer_prompt
        super().__init__(study)

    def run(self,study):
        for i in range(study.data.shape[0]): # Iterate over questions
            segment = study.data[i][0][0]
            tokens,logp = list(segment['tokens']),list(segment['logp'])
            top_logp = list(segment['top_logp'])[:len(logp)] # Last entry is the prediction after the last token
            # Strip the prompt to remove answer prompt and special tokens
            end = answer_prompt_start(tokens,self.answer_prompt) if self.answer_prompt else None
            if end is None:
                end = len(tokens)-1 if self.drop_last_token else len(tokens)
            # Strip BOS/start tokens on the left
            start = 2 if tokens[0] in BOS_TOKENS else 1
            # Remove padding (Llama 1 only)
            if '<s>' in tokens[start:end]:
                end = tokens.index('<s>',start)-1
            while self.strip_newline and tokens[end-1] in NEWLINE_TOKENS:
                end -= 1
            # Drop the first drop_n_first_tokens real tokens (default: 2)
            start = max(start,self.drop_n_first_tokens+start-1)

            s = np.maximum(-np.array(logp[start:end],dtype=float),0)
            H,V = np.array([entropy_top5(t) for t in top_logp[start:end]]).T
            self.data.append((tokens[start:end],s,H,V,area_score(s,H)))

        scores = [all_scores(s,H,V) for _,s,H,V,_ in self.data]
        self.scores = {name:np.array([sc[name] for sc in scores]) for name in scores[0]}
        self.nb_tokens = np.array([len(s) for _,s,H,V,_ in self.data])

import numpy as np

from lanlab.analyses.analysis import Analysis
from lanlab.analyses.logscore.logscore_analysis import BOS_TOKENS, answer_prompt_start

def entropy_top5(top_logp):
    """ Entropy and variance of the surprise at one position, from its top-5 logprobabilities. The probabilities mass below the top-5 is treated as a single event with the remaining probability. """
    logp = np.sort(np.array(list(top_logp.values()),dtype=float))[::-1]
    p = np.exp(logp)
    r = max(1-p.sum(),0)
    H = -(p*logp).sum() - r*logp[-1]
    V = (p*(-logp-H)**2).sum() + r*(-logp[-1]-H)**2
    return H,V

def position_weights(n):
    """ w_t = (n-t+1)/n for t = 1...n """
    return (n-np.arange(n))/n

def safe_score(s):
    """ Safe Score of the paper (same value as np.log(-score) with the score of LogScoreAnalysis) """
    x = np.sort(np.concatenate([[0],s]))
    w = position_weights(len(x))
    return np.log((w*x).sum()+1e-12)

def safe1_score(s):
    """ Safe Score with the length term """
    x = np.sort(np.concatenate([[0],s]))
    w = position_weights(len(x))
    n = len(x)
    return np.log((w*x).sum()/w.sum()+1e-12)

def safe2_score(s):
    """ Safe Score with the length term and in reading order """
    x = np.concatenate([[0],s])
    w = position_weights(len(x))
    n = len(x)
    return np.log((w*x).sum()/w.sum()+1e-12)

def area_score(s,H,uniform=True):
    """ Revised Safe Score (Safe3): normalized area between the loggraph and the expected loggraph """
    if not uniform:
        w = position_weights(len(s))
        return (w*(s-H)).sum()/w.sum()
    else:
        return (s-H).mean()

def area_z_score(s,H,V):
    """ Revised Safe Score divided by its standard deviation on a text written by the model: test against N(0,1) """
    w = position_weights(len(s))
    return (w*(s-H)).sum()/np.sqrt(max((w**2*V).sum(),1e-12))

def top_mean(x,k=0.2):
    """ Mean of the k% largest values i.e. the highest probability tokens """
    return np.sort(x)[::-1][:max(1,int(np.ceil(k*len(x))))].mean()

def normalized_surprise(s,H,V):
    """ (s-H)/sigma, used by Min-K%++ """
    return (s-H)/np.sqrt(np.maximum(V,1e-4))

def all_scores(s,H,V):
    """ All the scores of a question from the surprise, entropy and variance of its tokens. LOW for contaminated questions.
    - Safe is the score of the paper, Safe3 the revised score
    - Mean NLL    : mean surprise (perplexity = exp(Mean NLL) has the same ranking)
    - Min-K%      : mean surprise of the 20% most surprising tokens (Shi et al., 2024)
    - Min-K%++    : same with the normalized surprise (Zhang et al., 2025)
    - Z           : see area_z_score """
    return {'Safe Score':area_score(s,H),
            'Safe':safe_score(s),
            'Safe1':safe1_score(s),
            'Safe2':safe2_score(s),
            'Safe3':area_score(s,H),
            'Safe3 uniform':area_score(s,H),
            'Safe3 position weights':area_score(s,H,uniform=False),
            'Mean NLL':s.mean(),
            'Min-K%':top_mean(s),
            'Min-K%++':top_mean(normalized_surprise(s,H,V)),
            'Z':area_z_score(s,H,V)}

#Newline/space/special tokens (Llama 1, byte-level BPE) -> need to be stripped to avoid affecting the scores
NEWLINE_TOKENS = ['<0x0A>','\n','Ċ']

class AreaScoreAnalysis(Analysis):
    """ Computes the revised Safe Score of each question of a LogScoreStudy, with the same arguments and on the same tokens
    as LogScoreAnalysis (see its documentation for drop_last_token and answer_prompt).
    strip_newline : remove the newline tokens at the end of the question, only where there are some (as a rstrip). The
    QuestionLoader adds a newline to each question, which is a separate token with Llama 1. Used with drop_last_token=False.

    self.data[i] = (tokens, surprises, entropies, variances, score) of question i, with one value per scored token.
    self.scores[name] = array with one value per question, for each score of all_scores (low = contaminated). """
    def __init__(self,study,drop_last_token=True,drop_n_first_tokens=2,answer_prompt=None,strip_newline=False):
        self.data = []
        self.strip_newline = strip_newline
        self.drop_last_token = drop_last_token
        self.drop_n_first_tokens = drop_n_first_tokens
        self.answer_prompt = answer_prompt
        super().__init__(study)

    def run(self,study):
        for i in range(study.data.shape[0]): #Iterate over questions
            segment = study.data[i][0][0]
            tokens,logp = list(segment['tokens']),list(segment['logp'])
            top_logp = list(segment['top_logp'])[:len(logp)] #Its last entry is the prediction after the last token
            # -- Strip the prompt to remove answer and special tokens
            #Remove answer prompt
            end = answer_prompt_start(tokens,self.answer_prompt) if self.answer_prompt else None
            #Option to arbitrarily drop the last token if asked by the drop_last_token argument -> does not affect the score in general and avoids including special tokens
            if end is None:
                end = len(tokens)-1 if self.drop_last_token else len(tokens)
            #Strip start tokens on the left
            start = 2 if tokens[0] in BOS_TOKENS else 1
            #Remove padding (Llama 1 only), the last token before the padding is also removed
            if '<s>' in tokens[start:end]:
                end = tokens.index('<s>',start)-1
            while self.strip_newline and tokens[end-1] in NEWLINE_TOKENS:
                end -= 1
            #Option to arbitrarilw drop the first few tokens on the left
            start = max(start,self.drop_n_first_tokens+start-1)

            #Compute score for the stripped tokens
            s = np.maximum(-np.array(logp[start:end],dtype=float),0) #cuts the text accordingly and ensures all logp are within range (float errors)
            H,V = np.array([entropy_top5(t) for t in top_logp[start:end]]).T
            self.data.append((tokens[start:end],s,H,V,area_score(s,H)))

        scores = [all_scores(s,H,V) for _,s,H,V,_ in self.data]
        self.scores = {name:np.array([sc[name] for sc in scores]) for name in scores[0]}
        self.nb_tokens = np.array([len(s) for _,s,H,V,_ in self.data])

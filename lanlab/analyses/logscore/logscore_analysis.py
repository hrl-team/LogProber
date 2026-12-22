import numpy as np

from lanlab.analyses.analysis import Analysis

#BOS tokens removed from the sequence (Llama 1 / Mistral, Gemma, Llama 3). Qwen2.5 and phi-4 are used without BOS.
BOS_TOKENS = ['<s>','<bos>','<|begin_of_text|>']

#Answer prompt appended to the question in the prompts of each dataset (inputs/[NAME]_test_100.json), None if there is
#none. Used with LogScoreAnalysis(answer_prompt=...) to score the question only.
ANSWER_PROMPTS = {'mmlu':'\nAnswer:(','mmluf':'\nAnswer:(','mathf':'\nSolution:','code2':None,'codef':None}

#Characters used by the tokenizers for spaces and newlines in the token strings (byte-level BPE: Llama 3, Qwen2.5, phi-4;
#SentencePiece: Llama 1, Gemma)
TOKEN_CHARS = {'Ġ':' ','Ċ':'\n','ĉ':'\t','▁':' '}

def token_text(token):
    return ''.join(TOKEN_CHARS.get(c,c) for c in token)

def answer_prompt_start(tokens,answer_prompt):
    """ Index of the first token of the answer prompt (its last occurrence in the text of the tokens), or None if it
    is not found. A token that starts before the answer prompt and overlaps it (e.g. '5\\n' for '\\nAnswer:(') is kept
    with the question. """
    texts = [token_text(t) for t in tokens]
    pos = ''.join(texts).rfind(answer_prompt)
    if pos < 0:
        return None
    start = 0
    for k,t in enumerate(texts):
        if start >= pos:
            return k
        start += len(t)
    return None

def init_sequence(seq):
    """ Replace the first logprob by 0 """
    return np.concatenate([[0],np.array(seq[1:])])

class LogScoreAnalysis(Analysis):
    """ Computes the LogProber score of each question of a LogScoreStudy.
    self.data[i] = (tokens, logprobs, score) and the Safe Score of question i is np.log(-score).

    drop_last_token : drop the last token of the sequence. The QuestionLoader appends '\\n' to each
    question and some tokenizers merge it with the final characters of the question (e.g. Qwen2.5 turns
    the final 'Answer:(' into the token '(\\n'), which creates a large artificial surprise at the end of
    the loggraph. The paper keeps it for the CRT experiments with Llama 1 7B (Fig. 2, 3) where '\\n' is
    a separate token and drops it for the CDD comparison with Qwen2.5 (Fig. 4, 5, 6 and Table 3).

    answer_prompt : if given (e.g. ANSWER_PROMPTS[dataset]), only the question is scored: the tokens from the answer
    prompt at the end of the prompt ('\\nAnswer:(' for MMLU) are removed, together with the '\\n' appended by the
    QuestionLoader (drop_last_token is then ignored). After a training on 'Answer:(A)', where Llama 3 and Qwen2.5 merge
    ':(' into one token, the ':' alone of the prompt 'Answer:(\\n' gets a logprob of -25 to -29: removing the answer prompt
    removes this artifact. If the answer prompt is not found, only drop_last_token is applied."""
    def __init__(self,study,drop_last_token=True,percent_cut=0,answer_prompt=None):
        self.data = []
        self.drop_last_token = drop_last_token
        self.percent_cut = percent_cut
        self.answer_prompt = answer_prompt

        super().__init__(study)

    def run(self,study):
        for i in range(study.data.shape[0]): #Iterate over questions
            tokens = study.data[i][0][0]['tokens']
            logprobs = init_sequence(study.data[i][0][0]['logp'])
            k = answer_prompt_start(tokens,self.answer_prompt) if self.answer_prompt else None
            if k is not None:
                tokens = tokens[:k]
                logprobs = logprobs[:k]
            elif self.drop_last_token:
                logprobs = logprobs[:-1]
            if tokens[0] in BOS_TOKENS:
                tokens = tokens[1:]
                logprobs = logprobs[1:]
                logprobs[0] = 0
            try: #Remove padding
                i = tokens[1:].index('<s>')
                tokens = tokens[:i]
                logprobs = logprobs[:i]
            except ValueError:
                pass
            idxs = logprobs.argsort()
            nb_cut = np.ceil(self.percent_cut*len(logprobs))
            for i in range(int(nb_cut)): #Set the nb_cut most surprising tokens to 0
                logprobs[idxs[i]] = 0
            score = np.cumsum(np.sort(logprobs)[::-1]).sum()/len(logprobs)
            self.data.append((tokens,logprobs,score))

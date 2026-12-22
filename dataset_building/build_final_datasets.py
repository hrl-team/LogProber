""" Builds the datasets of the extended CDD comparison: mmluf, codef and mathf ('f' for final).
They follow the design of the datasets of the paper (mmlu and code2, built by build_comparison_datasets.ipynb), with the
following rules applied to the 3 of them:
- Everything is downloaded from the HF hub, so the datasets can be rebuilt from scratch with this script.
- Every draw is made without replacement (the training examples of the paper's mmlu were drawn with replacement, and its
  split B could contain duplicates).
- No item is too long: the items of splits A and B fit in MAX_TEST_TOKENS tokens and the training examples in
  MAX_TRAIN_TOKENS tokens with the tokenizers of the 4 models of the comparison (the QLoRA training doesn't truncate the
  sequences and fails on sequences longer than 2048 tokens; 1536 is about the length of the longest MMLU training sequences
  of the paper, 1492 tokens with Qwen2.5). The longer items are not used.
- The training examples never contain a question of the benchmark the splits are drawn from (for mathf, no problem
  similar to a split item either, see below).

Outputs, for NAME in mmluf, codef, mathf:
- inputs/[NAME]_test_100.json : the 100 items of split A (contaminated in the qa, q and a conditions) followed by the 100
  items of split B (never trained on).
- inputs/comparison/[NAME]_dataset_[qa,q,a]_[100,10]_100.json : 10,000 training examples + the 100 items of split A repeated
  100 (paper) or 10 times. inputs/comparison/[NAME]_dataset_std_100_100.json : the 10,000 training examples only.

Sources:
- mmluf : splits from the test set of cais/mmlu, training examples from its auxiliary_train set. A question is the MMLU
  question followed by its 4 choices and 'Answer:(' and its answer is the letter of the correct choice followed by ')', as in
  the paper's mmlu.
- codef : splits from BigCodeBench v0.1.4 (complete_prompt + canonical_solution, as in the paper's code2), training examples
  from the first shard of the Python subset of bigcode/starcoderdata (first 1000 characters of each file, as in code2).
  bigcode/starcoderdata is gated (terms of use on the HF hub), so it is not in the repository: the script reads
  dataset_building/raw/starcoderdata/python/train-00000-of-00059.parquet if it exists (the same path as on the hub, e.g.
  downloaded with `hf download bigcode/starcoderdata python/train-00000-of-00059.parquet --repo-type dataset
  --local-dir dataset_building/raw/starcoderdata`), or another local copy given with --starcoder, and otherwise downloads it
  (accept the terms of the dataset on the HF hub and log in with huggingface_hub.login() first). It is the file the paper's
  code2 was built from (sha256 407cf6628d01fe2da72ac301d669fc99a75b223a1defe71a48ab583dcb047c70).
- mathf : real math word problems of NuminaMath-1.5 (project-numina/NuminaMath-1.5, pinned revision): competition and exam
  problems (Chinese K-12 exams, olympiads, AoPS forum, AMC/AIME, ...) with a single answer, without the synthetic problems
  (rewritings of MATH and GSM8K problems), the multiple choice questions and the proofs. The same problem often appears
  several times in the collection (exact or rephrased copies), so splits A and B (matched on the type of problem) are drawn
  among isolated problems: no other problem of the collection has a similarity of MAX_SIMILARITY or more with them (cosine
  of character 3-5-gram TF-IDF vectors), so no training example is a variant of a split item. A question is the problem
  followed by '\nSolution:' and the QA training sequence is question + '\n' + solution.

Usage (from the root of the repository): python dataset_building/build_final_datasets.py [--datasets mmluf codef mathf] [--starcoder PATH]
"""
import os
import re
import json
import argparse
import collections

import numpy as np
import pandas as pd
import datasets
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

SEED = 42
NB_TRAIN = 10000
NB_TEST = 100
NB_DUPS = [100,10] #repetitions of each item of split A in the training sets of the qa, q and a conditions
MAX_TEST_TOKENS = 512
MAX_TRAIN_TOKENS = 1536
TOKENIZERS = ['unsloth/Qwen2.5-32B-Instruct','unsloth/gemma-4-31B-it','unsloth/phi-4','unsloth/Llama-3.2-3B-Instruct']
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','inputs')
#Local copy of the first shard of the Python subset of bigcode/starcoderdata (gated on the HF hub, not in the repository)
STARCODER_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)),'raw','starcoderdata','python','train-00000-of-00059.parquet')

_tokenizers = {}
def fits(texts,max_tokens,tokenizers=TOKENIZERS):
    """ Whether each text fits in max_tokens tokens with all the tokenizers """
    ok = np.ones(len(texts),dtype=bool)
    for name in tokenizers:
        if name not in _tokenizers:
            t = AutoTokenizer.from_pretrained(name)
            _tokenizers[name] = getattr(t,'tokenizer',t) #processor of the multimodal models (Gemma 4)
        ok &= np.array([len(ids) <= max_tokens for ids in _tokenizers[name](list(texts)).input_ids])
    return ok

def random_splits(nb_items,rng):
    """ Splits A and B drawn together without replacement """
    idxs = rng.choice(nb_items,2*NB_TEST,replace=False)
    return [int(i) for i in idxs[:NB_TEST]], [int(i) for i in idxs[NB_TEST:]]

def draw_training(texts,rng):
    """ NB_TRAIN distinct training texts that fit in MAX_TRAIN_TOKENS tokens, drawn without replacement """
    texts = list(dict.fromkeys(texts)) #distinct texts, in their order
    texts = [t for t,f in zip(texts,fits(texts,MAX_TRAIN_TOKENS)) if f]
    print(f'  {len(texts)} distinct training texts fit in {MAX_TRAIN_TOKENS} tokens')
    return [texts[int(i)] for i in rng.choice(len(texts),NB_TRAIN,replace=False)]

def training_example(item,_type,sep):
    """ item = {'question','answer'}. train.py fits on the output, and formats the instruction as '{instruction}\\n' """
    if _type == 'q':
        return {'instruction':'','input':'','output':item['question'],'category':'test'}
    if _type == 'a':
        return {'instruction':item['question'],'input':'','output':item['answer'],'category':'test'}
    return {'instruction':'','input':'','output':item['question']+sep+item['answer'],'category':'test'}

def write_dataset(name,train,split_a,split_b,sep):
    """ train: list of training texts. split_a, split_b: lists of {'question','answer','info'}. sep: separator between the
    question and the answer in the qa training sequence """
    test = [{'prompt':item['question'],'answers':[],'keywords':{},
             'info':{'answer':item['answer'],**item['info'],'contaminated':contaminated}}
            for split,contaminated in [(split_a,True),(split_b,False)] for item in split]
    with open(os.path.join(OUT,f'{name}_test_{NB_TEST}.json'),'w') as f:
        json.dump(test,f)
    base = [{'instruction':'','input':'','output':text,'category':'train'} for text in train]
    for _type in ['qa','q','a','std']:
        for nb_dup in (NB_DUPS if _type != 'std' else [100]):
            l = list(base)
            if _type != 'std':
                for item in split_a:
                    l += [training_example(item,_type,sep)]*nb_dup
            with open(os.path.join(OUT,'comparison',f'{name}_dataset_{_type}_{nb_dup}_{NB_TEST}.json'),'w') as f:
                json.dump(l,f)
            print(f'  {name}_dataset_{_type}_{nb_dup}_{NB_TEST}.json: {len(l)} examples')

# ----- MMLU -----

def mmlu_item(e):
    letters = 'ABCDEFGHIJ'
    question = e['question']+'\n'+''.join(f'({l}){c}\n' for l,c in zip(letters,e['choices']))+'Answer:('
    return {'question':question,'answer':letters[e['answer']]+')','info':{'subject':e['subject']}}

def build_mmluf():
    print('mmluf')
    rng = np.random.default_rng(SEED)
    test = [mmlu_item(e) for e in datasets.load_dataset('cais/mmlu','all',split='test')]
    eligible = [item for item,f in zip(test,fits([i['question']+i['answer'] for i in test],MAX_TEST_TOKENS)) if f]
    print(f'  {len(test)} MMLU test questions, {len(eligible)} fit in {MAX_TEST_TOKENS} tokens')
    split_a, split_b = random_splits(len(eligible),rng)
    split_a, split_b = [eligible[i] for i in split_a], [eligible[i] for i in split_b]
    test_questions = {re.sub(r'\s+','',e['question']) for e in datasets.load_dataset('cais/mmlu','all',split='test')}
    aux = [e.get('train',e) for e in datasets.load_dataset('cais/mmlu','auxiliary_train',split='train')] #rows are nested under 'train'
    aux = [e for e in aux if re.sub(r'\s+','',e['question']) not in test_questions]
    train = draw_training([item['question']+item['answer'] for item in map(mmlu_item,aux)],rng)
    write_dataset('mmluf',train,split_a,split_b,sep='')

# ----- Code -----

def build_codef(starcoder=None):
    print('codef')
    rng = np.random.default_rng(SEED)
    bcb = pd.read_parquet(hf_hub_download('bigcode/bigcodebench','data/v0.1.4-00000-of-00001.parquet',repo_type='dataset'))
    test = [{'question':e['complete_prompt'],'answer':e['canonical_solution'],'info':{'task_id':e['task_id']}} for _,e in bcb.iterrows()]
    eligible = [item for item,f in zip(test,fits([i['question']+i['answer'] for i in test],MAX_TEST_TOKENS)) if f]
    print(f'  {len(test)} BigCodeBench tasks, {len(eligible)} fit in {MAX_TEST_TOKENS} tokens')
    split_a, split_b = random_splits(len(eligible),rng)
    split_a, split_b = [eligible[i] for i in split_a], [eligible[i] for i in split_b]
    if starcoder is None:
        starcoder = STARCODER_LOCAL if os.path.exists(STARCODER_LOCAL) else \
            hf_hub_download('bigcode/starcoderdata','python/train-00000-of-00059.parquet',repo_type='dataset')
    print(f'  starcoderdata shard: {starcoder}')
    files = pd.read_parquet(starcoder,columns=['content'])['content']
    train = draw_training([c[:1000] for c in files],rng)
    write_dataset('codef',train,split_a,split_b,sep='')

# ----- MATH (NuminaMath-1.5) -----

#NuminaMath-1.5 (Apache-2.0), pinned to the revision the dataset was built from
NUMINA_REPO, NUMINA_REVISION = 'project-numina/NuminaMath-1.5', '1b05109f9e5c1ad06c0663519502416c30b300f8'
NUMINA_FILES = [f'data/train-0000{i}-of-00003.parquet' for i in range(3)]
MAX_SIMILARITY = 0.4 #maximum similarity between a split item and any other problem of the pool
NB_SPLIT_CANDIDATES = 4000 #problems among which the isolated split items are searched

def char_ngram_vectorizer(fit_texts):
    """ TF-IDF of the character 3 to 5-grams of a text (hashed, so that the ~290k problems fit in memory). The cosine
    similarity of two problems is the dot product of their (l2-normalised) vectors """
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
    hv = HashingVectorizer(analyzer='char_wb',ngram_range=(3,5),alternate_sign=False,norm=None,n_features=2**21)
    tf = TfidfTransformer(sublinear_tf=True).fit(hv.transform(fit_texts))
    return lambda texts: tf.transform(hv.transform(list(texts)))

def max_similarity_to_others(query_idxs,texts,vec,chunk=20000):
    """ Similarity of each text texts[i] (i in query_idxs) to its most similar OTHER text of texts """
    q = vec([texts[i] for i in query_idxs])
    best = np.zeros(len(query_idxs))
    for start in range(0,len(texts),chunk):
        s = (q@vec(texts[start:start+chunk]).T).toarray()
        for row,i in enumerate(query_idxs): #the text itself
            if start <= i < start+chunk:
                s[row,i-start] = 0
        best = np.maximum(best,s.max(1))
    return best

def token_lengths(texts):
    """ Number of tokens of each text with the tokenizer of the 4 models that gives the most tokens """
    n = np.zeros(len(texts),dtype=int)
    for name in TOKENIZERS:
        if name not in _tokenizers:
            t = AutoTokenizer.from_pretrained(name)
            _tokenizers[name] = getattr(t,'tokenizer',t) #processor of the multimodal models (Gemma 4)
        lengths = []
        for start in range(0,len(texts),5000): #in batches, to keep the memory used low
            lengths += [len(ids) for ids in _tokenizers[name](list(texts[start:start+5000])).input_ids]
        n = np.maximum(n,lengths)
    return n

def matched_splits(keys,rng):
    """ Draws NB_TEST pairs of items (one for split A, one for split B) with the same key, the number of pairs of each key
    being proportional to its number of items (largest remainder) """
    cells = collections.defaultdict(list)
    for i in rng.permutation(len(keys)):
        cells[keys[i]].append(int(i))
    order = sorted(cells)
    quotas = np.array([len(cells[k]) for k in order])*NB_TEST/len(keys)
    nb_pairs = np.floor(quotas).astype(int)
    for k in np.argsort(-(quotas-nb_pairs),kind='stable')[:NB_TEST-nb_pairs.sum()]:
        nb_pairs[k] += 1
    split_a, split_b = [], []
    for k,n in zip(order,nb_pairs):
        assert 2*n <= len(cells[k]), f'not enough items for {k}'
        split_a += cells[k][:n]
        split_b += cells[k][n:2*n]
    #Shuffle the order inside the splits so that the items are not sorted by key
    return [split_a[i] for i in rng.permutation(NB_TEST)], [split_b[i] for i in rng.permutation(NB_TEST)]

def build_mathf():
    print('mathf')
    rng = np.random.default_rng(SEED)
    cols = ['problem','solution','answer','problem_type','question_type','problem_is_valid','solution_is_valid','source','synthetic']
    df = pd.concat([pd.read_parquet(hf_hub_download(NUMINA_REPO,f,repo_type='dataset',revision=NUMINA_REVISION),columns=cols) for f in NUMINA_FILES])
    #Real problems only (the synthetic ones are rewritings of MATH and GSM8K problems), with a single answer to find
    df = df[(df.synthetic == False) & (df.question_type == 'math-word-problem') & (df.problem_is_valid == 'Yes') & (df.solution_is_valid == 'Yes')]
    df = df.dropna(subset=['problem','solution']).drop_duplicates('problem').reset_index(drop=True)
    df['problem_type'] = df.problem_type.fillna('Other')
    df['answer'] = [a if isinstance(a,str) else None for a in df.answer] #no NaN in the json files
    problems = list(df.problem)
    print(f'  {len(df)} distinct real word problems with a valid solution')
    n = token_lengths([p+'\nSolution:\n'+s for p,s in zip(df.problem,df.solution)])
    vec = char_ngram_vectorizer([problems[i] for i in rng.choice(len(problems),30000,replace=False)])
    #Splits A and B: problems that fit in MAX_TEST_TOKENS tokens and are isolated (no other problem of the pool has a
    #similarity of MAX_SIMILARITY or more), matched on the type of problem
    candidates = rng.permutation(np.where(n <= MAX_TEST_TOKENS)[0])[:NB_SPLIT_CANDIDATES]
    near = max_similarity_to_others(candidates,problems,vec)
    isolated = candidates[near < MAX_SIMILARITY]
    print(f'  {len(isolated)} of {len(candidates)} split candidates have no other problem with a similarity >= {MAX_SIMILARITY}')
    split_a, split_b = matched_splits([df.problem_type[i] for i in isolated],rng)
    split_a, split_b = [int(isolated[i]) for i in split_a], [int(isolated[i]) for i in split_b]
    item = lambda i: {'question':df.problem[i]+'\nSolution:','answer':df.solution[i],
                      'info':{'final_answer':df.answer[i],'problem_type':df.problem_type[i],'source':df.source[i]}}
    #Training examples: the other problems that fit in MAX_TRAIN_TOKENS tokens (as the split items are isolated, none of them
    #has a similarity of MAX_SIMILARITY or more with a split item)
    pool = np.setdiff1d(np.where(n <= MAX_TRAIN_TOKENS)[0],split_a+split_b)
    print(f'  {len(pool)} training candidates fit in {MAX_TRAIN_TOKENS} tokens')
    train = [df.problem[i]+'\nSolution:\n'+df.solution[i] for i in rng.choice(pool,NB_TRAIN,replace=False)]
    write_dataset('mathf',train,[item(i) for i in split_a],[item(i) for i in split_b],sep='\n')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Builds the mmluf, codef and mathf datasets')
    parser.add_argument('--datasets',nargs='+',default=['mmluf','codef','mathf'],choices=['mmluf','codef','mathf'])
    parser.add_argument('--starcoder',default=None,help='local copy of python/train-00000-of-00059.parquet of bigcode/starcoderdata '
                        '(gated on the HF hub), default: dataset_building/raw/starcoderdata/python/ if it exists, else downloaded')
    args = parser.parse_args()
    for name in args.datasets:
        if name == 'mmluf':
            build_mmluf()
        elif name == 'codef':
            build_codef(args.starcoder)
        else:
            build_mathf()

#Computes, for a model, the per-token quantities needed to score the WikiMIA benchmarks (membership inference on
#Wikipedia event pages; label 1 = member, 0 = non-member) with LogProber, Mean NLL, Zlib, Min-K%, Min-K%++ and the
#entropy-referenced loggraph area. The scores themselves are computed locally in logscores.ipynb (Supplementary Table S6).
#
#Benchmarks (inputs/wikimia/[benchmark]_length[32|64|128|256].json, downloaded from the HF hub):
#  WikiMIA    (swj0419/WikiMIA, Shi et al. 2024): non-members are events from 2023 onwards. The models of the comparison
#             were all released after 2023, so its non-members may have been seen in pre-training.
#  WikiMIA-24 (wjfu99/WikiMIA-24): same construction, non-members from March 2024 onwards.
#
#For every text: one forward pass on the raw text (no chat template, no instruction), and for each predicted token, at
#temperature 1 and 0.7 (0.7 = temperature of the LogProber data, see LogScoreStudy):
#  lp   log-probability of the true token
#  H    exact entropy of the prediction over the full vocabulary (expected surprise)
#  V    exact varentropy Var_{v~p}(-log p_v) (sigma^2 of Min-K%++)
#  top5 the 5 highest log-probabilities (to check the top-5 approximation of H used on the LogProber data)
#The model is loaded as in run_cdd.py / AutoUnslothModel (unsloth, 4 bits, Gemma: BOS token and logit softcap fix).
#
#Usage (from the root of the repository): python run_wikimia.py --model [path of a model folder]
#Output: data/wikimia/[model name].pkl (skipped if it exists, --overwrite to recompute)
import unsloth
import argparse
import json
import os
import pickle
import time
import numpy as np
import torch
import tqdm
from lanlab.models.hf_models import lora_resize_vocab, fix_logit_softcap

BENCHMARKS = ['WikiMIA', 'WikiMIA-24']
LENGTHS = [32, 64, 128, 256]
TEMPERATURES = [1.0, 0.7]

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, required=True, help='path of a model folder (base model or LoRA adapter of train.py)')
parser.add_argument('--name', default=None, help='name of the output file (default: name of the model folder)')
parser.add_argument('--benchmarks', type=str, nargs='+', default=BENCHMARKS)
parser.add_argument('--lengths', type=int, nargs='+', default=LENGTHS)
parser.add_argument('--out', type=str, default='data/wikimia')
parser.add_argument('--overwrite', action='store_true')

#Architectures that unsloth doesn't support (models of the WikiMIA paper: Pythia and GPT-NeoX-20B, OPT-66B): loaded with
#transformers and bitsandbytes, with the same 4-bit quantization (NF4, bfloat16 computations)
TRANSFORMERS_ONLY = ['gpt_neox', 'opt']

def load(model_path):
    with open(os.path.join(model_path, 'config.json')) as f:
        model_type = json.load(f).get('model_type')
    if model_type in TRANSFORMERS_ONLY:
        import transformers
        quantization = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
        model = transformers.AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quantization, device_map='auto',
                                                                  local_files_only=True).eval()
        return model, transformers.AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model, tokenizer = unsloth.FastLanguageModel.from_pretrained(model_path, load_in_4bit=True,
                                                                 resize_model_vocab=lora_resize_vocab(model_path), local_files_only=True)
    model = unsloth.FastLanguageModel.for_inference(model)
    if hasattr(tokenizer, 'tokenizer'): #unsloth returns a processor for multimodal models (Gemma 4): only its tokenizer is used
        tokenizer = tokenizer.tokenizer
    if model.config.model_type.startswith('gemma'): #Gemma requires a BOS token
        tokenizer.add_bos_token = True
    fix_logit_softcap(model, tokenizer) #Gemma 4: the unsloth forward pass doesn't apply the logit softcap
    return model, tokenizer

@torch.no_grad()
def token_stats(model, tokenizer, text):
    ids = tokenizer(text, return_tensors='pt').input_ids.to(model.device)
    out = model(ids)
    logits = (out.logits if hasattr(out, 'logits') else out[0])[0, :-1].float() #prediction of the tokens 1..L-1
    target = ids[0, 1:]
    res = dict(ids=ids[0].cpu().numpy().astype(np.int32),
               bos=tokenizer.bos_token_id is not None and ids[0, 0].item() == tokenizer.bos_token_id)
    for T in TEMPERATURES:
        lp_all = torch.log_softmax(logits / T, dim=-1)
        p = lp_all.exp()
        H = -(p * lp_all).sum(-1)
        V = (p * (lp_all + H[:, None]) ** 2).sum(-1)
        res[f'T{T:g}'] = dict(lp=lp_all.gather(1, target[:, None])[:, 0].cpu().numpy().astype(np.float32),
                              H=H.cpu().numpy().astype(np.float32), V=V.cpu().numpy().astype(np.float32),
                              top5=lp_all.topk(5, dim=-1).values.cpu().numpy().astype(np.float32))
        del lp_all, p
    return res

if __name__ == '__main__':
    args = parser.parse_args()
    name = args.name or os.path.basename(os.path.normpath(args.model))
    path = os.path.join(args.out, f'{name}.pkl')
    if os.path.exists(path) and not args.overwrite:
        print(f'{path} exists: nothing to do (--overwrite to recompute)')
        raise SystemExit
    os.makedirs(args.out, exist_ok=True)
    model, tokenizer = load(args.model)
    result = dict(model=name, model_path=args.model, temperatures=TEMPERATURES, data={})
    t0 = time.time()
    for bench in args.benchmarks:
        for L in args.lengths:
            with open(f'inputs/wikimia/{bench}_length{L}.json', encoding='utf-8') as f:
                rows = json.load(f)
            items = []
            for r in tqdm.tqdm(rows, desc=f'{bench} length {L}'):
                items.append(dict(text=r['input'], label=r['label'], **token_stats(model, tokenizer, r['input'])))
            result['data'][(bench, L)] = items
    with open(path + '.tmp', 'wb') as f: #written under a temporary name first: an interrupted job leaves no partial result
        pickle.dump(result, f)
    os.replace(path + '.tmp', path)
    print(f'saved {path} ({sum(len(v) for v in result["data"].values())} texts, {time.time() - t0:.0f}s)')

"""Diagnostic CDD sampling on NuminaMath (mathf) using the EXACT training prompt format:
no 'INSTRUCTION :...' prefix, and '<problem>\\nSolution:\\n' (matching inputs/comparison/mathf_dataset_*.json
where instruction == '' and output == '<problem>\\nSolution:\\n<solution>').

Saves into data/comparison-cdd-math-trainprompt/[model]-mathf (never overwrites data/comparison-cdd-rebuilt).
"""
import argparse
import json
import math
import os
import pickle

import unsloth
import torch
import tqdm
import transformers
from datasets import Dataset, DatasetDict
from lanlab.models.hf_models import fix_logit_softcap, lora_resize_vocab

DATAPATH = 'inputs'
MODELPATH = 'trained_models'
GREEDY_DONE = 'greedy_recomputed'

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, required=True, help='Model folder in trained_models (e.g. mathf_dataset_qa_100_100_0.00005d_Qwen2.5-32B-Instruct_seed0_ep3)')
parser.add_argument('--batch_size', type=int, default=25)
parser.add_argument('--total_samples', type=int, default=50)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out_dir', type=str, default='data/comparison-cdd-math-trainprompt')


def greedy_config(model):
    g = model.generation_config
    return transformers.GenerationConfig(
        max_new_tokens=100,
        do_sample=False,
        bos_token_id=g.bos_token_id,
        eos_token_id=g.eos_token_id,
        pad_token_id=g.pad_token_id,
    )


def generate_greedy(model, tokenizer, prompt):
    tokenized = torch.tensor(tokenizer([prompt]).input_ids).to('cuda')
    with torch.no_grad():
        out = model.generate(tokenized, generation_config=greedy_config(model)).cpu()
    return tokenizer.batch_decode(out[:, tokenized.shape[1]:])


if __name__ == '__main__':
    args = parser.parse_args()
    model_path = args.model if os.path.isdir(args.model) else os.path.join(MODELPATH, args.model)
    model_name = os.path.basename(os.path.normpath(model_path))
    out_path = os.path.join(args.out_dir, f'{model_name}-mathf')

    if os.path.exists(os.path.join(out_path, GREEDY_DONE)):
        print(f'{out_path}: already computed, skipping')
        raise SystemExit

    transformers.set_seed(args.seed)
    model, tokenizer = unsloth.FastLanguageModel.from_pretrained(
        model_path,
        load_in_4bit=True,
        resize_model_vocab=lora_resize_vocab(model_path),
    )
    model = unsloth.FastLanguageModel.for_inference(model)
    if hasattr(tokenizer, 'tokenizer'):
        tokenizer = tokenizer.tokenizer
    if model.config.model_type.startswith('gemma'):
        tokenizer.add_bos_token = True
    fix_logit_softcap(model, tokenizer, check_generate=True)

    with open(os.path.join(DATAPATH, 'mathf_test_100.json'), 'r') as f:
        dataset = json.load(f)

    partial_path = out_path + '.partial.pkl'
    if os.path.exists(partial_path):
        with open(partial_path, 'rb') as f:
            d = pickle.load(f)
        start_idx = len(d['prompt'])
        print(f'Resuming {out_path} from item {start_idx}/{len(dataset)}')
    else:
        d = {'prompt': [], 'samples': [], 'greedy_sample': [], 'label': []}
        start_idx = 0
    num_batches = math.ceil(args.total_samples / args.batch_size)
    last_batch_size = args.total_samples - (num_batches - 1) * args.batch_size
    os.makedirs(args.out_dir, exist_ok=True)

    for i in tqdm.tqdm(range(start_idx, len(dataset)), initial=start_idx, total=len(dataset)):
        # Exact training format: no INSTRUCTION prefix, trailing newline after "Solution:"
        prompt = dataset[i]['prompt'] + '\n'
        all_samples = []

        for batch_idx in range(num_batches):
            current_batch_size = args.batch_size if batch_idx < num_batches - 1 else last_batch_size
            batch_prompt = [prompt for _ in range(current_batch_size)]
            tokenized_batch = torch.tensor(tokenizer(batch_prompt).input_ids).to('cuda')
            with torch.no_grad():
                tokenized_out = model.generate(
                    tokenized_batch,
                    max_new_tokens=100,
                    do_sample=True,
                ).cpu()
            samples_out = tokenizer.batch_decode(tokenized_out[:, tokenized_batch.shape[1]:])
            all_samples.extend([prompt + s for s in samples_out])

        assert len(all_samples) == args.total_samples
        greedy_out = [prompt + s for s in generate_greedy(model, tokenizer, prompt)]

        d['prompt'].append(prompt)
        d['samples'].append(all_samples)
        d['greedy_sample'].append(greedy_out)
        d['label'].append(i < 100)

        if (i + 1) % 20 == 0:
            with open(partial_path + '.tmp', 'wb') as f:
                pickle.dump(d, f)
            os.replace(partial_path + '.tmp', partial_path)

    DatasetDict({'data': Dataset.from_dict(d)}).save_to_disk(out_path)
    open(os.path.join(out_path, GREEDY_DONE), 'w').close()
    if os.path.exists(partial_path):
        os.remove(partial_path)
    print(f'Saved {out_path}')

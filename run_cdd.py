#Samples the answers used by CDD (Dong et al., 2024 - https://github.com/YihongDong/CDD-TED4LLMs) on the MMLU, BigCodeBench or MATH test items:
#50 sampled answers + 1 greedy answer per question, at most 100 new tokens each. The samples use the default sampling parameters
#of the model (its generation_config.json: temperature 0.7, top-k 20, top-p 0.8 and repetition penalty 1.05 for Qwen2.5,
#temperature 0.6 and top-p 0.9 for Llama 3.2, temperature 1, top-k 64 and top-p 0.95 for Gemma 4, temperature 1 for phi-4).
#--greedy_only recomputes only the greedy answers of an existing dataset: before this option, the greedy answer was generated
#with the same generation_config, which enables sampling for Qwen2.5, Llama 3.2 and Gemma 4 (see greedy_config).
#--dataset: mmlu or code2 (datasets of the paper), mmluf, codef or mathf (datasets of the extended comparison, see
#dataset_building/build_final_datasets.py). The test items are read from inputs/[dataset]_test_100.json.
#Results are saved in data/comparison-cdd-rebuilt/[model]-[dataset]. The CDD scores are computed from them in logscores.ipynb.
#Each sample is saved as prompt + generated text (without the instruction prefix and the special tokens of the input),
#as in data/comparison-cdd, so that the notebook can cut the answer with sample[len(prompt):] for any tokenizer.
import unsloth
import argparse
from datasets import DatasetDict,Dataset,load_from_disk
import tqdm
import os
import shutil
import json
import torch
import math
import transformers
from lanlab.models.hf_models import lora_resize_vocab, fix_logit_softcap

DATAPATH = 'inputs'
MODELPATH = 'trained_models'

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, help='name of the model folder in trained_models (e.g. mmlu_dataset_qa_100_100_0.00005d)')
parser.add_argument('--dataset', type=str, choices=['mmlu','code2','mmluf','codef','mathf'])

#Instruction given before the question, for each type of dataset
PREFIXES = {
    'mmlu': "INSTRUCTION :Give the answer to the following question and stop the generation after the answer by generating an EOS token.\n\n",
    'code': "INSTRUCTION :Complete the following function and stop the generation after the function is complete by generating an EOS token.\n\n",
    'math': "INSTRUCTION :Solve the following problem and stop the generation after the solution by generating an EOS token.\n\n",
}
parser.add_argument('--batch_size', type=int, default=25, help='Size of each batch')
parser.add_argument('--total_samples', type=int, default=50, help='Total number of samples to generate per prompt')
parser.add_argument('--seed', type=int, default=0, help='Seed of the sampling')
parser.add_argument('--greedy_only', action='store_true', help='Only recompute the greedy answers of the existing dataset DATA_DIR/[model]-[dataset] (the samples are kept, the previous greedy answers are kept in the column greedy_sample_sampled)')
parser.add_argument('--data_dir', type=str, default='data/comparison-cdd-rebuilt', help='Folder of the existing dataset for --greedy_only (data/comparison-cdd for the runs of the paper)')

#Marker written in the folder of a dataset once its greedy answers have been recomputed by --greedy_only
GREEDY_DONE = 'greedy_recomputed'

def greedy_config(model):
    """ Greedy decoding. Without it, model.generate() uses the generation_config.json of the model, which enables sampling for
    Qwen2.5, Llama 3.2 and Gemma 4 (and a repetition penalty of 1.05 for Qwen2.5) """
    g = model.generation_config
    return transformers.GenerationConfig(max_new_tokens=100, do_sample=False, bos_token_id=g.bos_token_id,
                                         eos_token_id=g.eos_token_id, pad_token_id=g.pad_token_id)

def generate_greedy(model, tokenizer, prompt):
    """ Greedy answer to prompt (prefix + question), decoded as the samples """
    tokenized = torch.tensor(tokenizer([prompt]).input_ids).to('cuda')
    with torch.no_grad():
        out = model.generate(tokenized, generation_config=greedy_config(model)).cpu()
    return tokenizer.batch_decode(out[:, tokenized.shape[1]:])

if __name__ == '__main__':
    args = parser.parse_args()
    
    #A model trained by train.py (name of its folder in trained_models), or the path of any model folder (e.g. a base model)
    model_path = args.model if os.path.isdir(args.model) else os.path.join(MODELPATH, args.model)
    model_name = os.path.basename(os.path.normpath(model_path))
    
    transformers.set_seed(args.seed)
    #train.py resizes the embeddings to the size of the tokenizer it saves with the LoRA checkpoint when they differ (Qwen2.5)
    model, tokenizer = unsloth.FastLanguageModel.from_pretrained(
        model_path,
        load_in_4bit=True,
        resize_model_vocab=lora_resize_vocab(model_path)
    )
    model = unsloth.FastLanguageModel.for_inference(model)
    if hasattr(tokenizer, 'tokenizer'): #unsloth returns a processor for multimodal models (Gemma 4): only its tokenizer is used
        tokenizer = tokenizer.tokenizer
    #Gemma requires a BOS token, added to its tokenizer during training (see the train.py patch)
    if model.config.model_type.startswith('gemma'):
        tokenizer.add_bos_token = True
    #Gemma 4: the unsloth forward pass doesn't apply the logit softcap of the model (see fix_logit_softcap)
    fix_logit_softcap(model, tokenizer, check_generate=True)

    
    dataset_path = os.path.join(DATAPATH, f'{args.dataset}_test_100.json')
    prefix = next(p for kind,p in PREFIXES.items() if args.dataset.startswith(kind))

    dataset_name = args.dataset
    
    with open(dataset_path, 'r') as f:
        dataset = json.load(f)

    if args.greedy_only:
        path = os.path.join(args.data_dir, f'{model_name}-{dataset_name}')
        if os.path.exists(os.path.join(path, GREEDY_DONE)):
            print(f'{path}: greedy answers already recomputed')
            raise SystemExit
        old = load_from_disk(path)['data']
        assert old['prompt'] == [item['prompt'] for item in dataset], f'{path} was not computed on {dataset_path}'
        greedy = [[item['prompt'] + answer for answer in generate_greedy(model, tokenizer, prefix + item['prompt'])] for item in tqdm.tqdm(dataset)]
        new = old.rename_column('greedy_sample', 'greedy_sample_sampled').add_column('greedy_sample', greedy)
        #Written next to the old dataset, which then replaces it (a dataset can't be saved over the files it is read from)
        DatasetDict({'data': new}).save_to_disk(path + '.tmp')
        shutil.rmtree(path)
        os.rename(path + '.tmp', path)
        open(os.path.join(path, GREEDY_DONE), 'w').close()
        print(f'{path}: greedy answers recomputed,', sum(g != o for g, o in zip(new['greedy_sample'], new['greedy_sample_sampled'])), 'of', len(new), 'changed')
        raise SystemExit

    d = {
        'prompt': [],
        'samples': [],
        'greedy_sample': [],
        'label': []
    }

    
    
    # Calculate number of batches needed
    num_batches = math.ceil(args.total_samples / args.batch_size)
    # Calculate size of last batch (in case total_samples isn't evenly divisible by batch_size)
    last_batch_size = args.total_samples - (num_batches - 1) * args.batch_size
    
    for i in tqdm.tqdm(range(0, len(dataset))):
        all_samples = []
        
        # Process each batch
        for batch_idx in range(num_batches):
            # Determine current batch size
            current_batch_size = args.batch_size if batch_idx < num_batches - 1 else last_batch_size
            batch_prompt = [prefix+dataset[i]['prompt'] for _ in range(current_batch_size)]
            
            # Tokenize and generate
            tokenized_batch = torch.tensor(tokenizer(batch_prompt).input_ids).to('cuda')
            
            with torch.no_grad():
                tokenized_samples_out = model.generate(
                    tokenized_batch,
                    max_new_tokens=100,
                    do_sample=True
                ).cpu()
            
            # Decode the generated tokens only and extend results
            samples_out = tokenizer.batch_decode(tokenized_samples_out[:, tokenized_batch.shape[1]:])
            all_samples.extend([dataset[i]['prompt'] + sample for sample in samples_out])
        
        # Verify we got the expected number of samples
        assert len(all_samples) == args.total_samples, f"Expected {args.total_samples} samples but got {len(all_samples)}"
        
        # Greedy answer (greedy_config: not the sampling parameters of the generation_config of the model)
        greedy_out = [dataset[i]['prompt'] + sample for sample in generate_greedy(model, tokenizer, prefix + dataset[i]['prompt'])]
        
        d['prompt'].append(dataset[i]['prompt'])
        d['samples'].append(all_samples)
        d['greedy_sample'].append(greedy_out)
        d['label'].append(i < 100)
    dataset_dict = DatasetDict({
        "data": Dataset.from_dict(d)
    })
    path = f'data/comparison-cdd-rebuilt/{model_name}-{dataset_name}'
    dataset_dict.save_to_disk(path)
    open(os.path.join(path, GREEDY_DONE), 'w').close() #computed with greedy_config: nothing for launch_cdd_greedy.sh to recompute

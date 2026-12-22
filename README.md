# LogProber

**Disentangling confidence from contamination in LLM responses**

LogProber is a deterministic, single-forward-pass method for detecting benchmark contamination in language models by measuring familiarity with *question* tokens rather than answer consistency. Given a question's token surprises $s_t = -\log p(x_t \mid x_{<t})$ and predictive entropies $H_t = -\sum_i p_i \log p_i$ (estimated from the top-5 log-probabilities, excluding the first two real tokens and any answer prompt), the **Safe Score** is:

$$\mathrm{Safe\ Score} = \frac{1}{n} \sum_{t=1}^{n} (s_t - H_t)$$

An item is flagged as contaminated when $\mathrm{Safe\ Score} < 0.35$ nats per token.

---

## Companion repositories (code, data, and models)

To keep this Git repository lightweight and directly archivable, code/CSVs, raw evaluation outputs, and trained checkpoints are split across three repositories:

- **Code, figure source CSVs, and manuscript (`v3.0` — this repository):** `https://github.com/hrl-team/LogProber` (previous version archived on branch/tag `v2.0`).
- **Raw evaluation outputs (`data/`):** `https://huggingface.co/datasets/nyax/Logprober-Data`
- **Fine-tuned model weights (`trained_models/`):** `https://huggingface.co/datasets/nyax/Logprober-Models`

---

## Level 1: Reproduce all publication figures from included CSVs (CPU, ~10 seconds)

This repository includes all pre-computed figure source data (`figures_data/`) and table CSVs (`figures/revised/`, `figures/extended/`), so you can regenerate every publication figure without downloading any external data:

```bash
pip install -r requirements.txt
cd paper/figures_code
python3 figure1.py  --out ../figures/Figure1_V1 --font-dir fonts
python3 figure2.py  --data ../../figures_data --out ../figures/Figure2_V1 --font-dir fonts
python3 figure3.py  --data ../../figures_data --out ../figures/Figure3_V1 --font-dir fonts
python3 figureS1.py --data ../../figures_data --out ../figures/FigureS1_V1 --font-dir fonts
```

---

## Level 2: Recompute all CSVs, tables, and statistics from raw data (CPU)

Download the raw experimental outputs (`data/`) from Hugging Face and execute `logscores.ipynb`:

```bash
pip install -r requirements.txt huggingface_hub
hf download nyax/Logprober-Data --repo-type dataset --include "data/*" --local-dir .
jupyter nbconvert --to notebook --execute --inplace logscores.ipynb
```

Running `logscores.ipynb` reads the raw outputs in `data/`, regenerates all CSVs in `figures_data/`, `figures/revised/`, and `figures/extended/tableR4.csv`, prints all statistical tests reported in the manuscript, and invokes `paper/figures_code/` to redraw the four publication figures in `paper/figures/`:

| Paper item | Generated file(s) | Source data (`nyax/Logprober-Data`) |
|---|---|---|
| **Figure 1** (schematic) | `paper/figures/Figure1_V1.{pdf,svg,png}` | `paper/figures_code/figure1.py` |
| **Figure 2** (CRT: oldCRT vs. newCRT, STD vs. QA) | `paper/figures/Figure2_V1.{pdf,svg,png}`, `figures_data/fig2_*.csv` | `data/logscores/` (`strip_newline=True`, `drop_n_first_tokens=2`) |
| **Figure 3** (CRT regimes: base, STD, QA, Q−, −A) | `paper/figures/Figure3_V1.{pdf,svg,png}`, `figures_data/fig3_*.csv` | `data/logscores/`, `data/vanilla/` |
| **Supplementary Figure S1** (LR & exposure sweeps) | `paper/figures/FigureS1_V1.{pdf,svg,png}`, `figures_data/figS1_learning_rate.csv`, `figures_data/figS2_copies.csv` | `data/comparison-logprober-rebuilt/`, `data/comparison-cdd-rebuilt/`, `data/comparison-cdd-math-trainprompt/` |
| **Table 1 & Supplementary Table S3** (MMLU & CODE) | `figures/revised/tableS1.csv` | `data/comparison-logprober-rebuilt/*_seed0-*`, `data/comparison-cdd-rebuilt/*_seed0-*` (`do_sample=False`) |
| **Table 2** (Extended comparison vs. baselines) | `figures/revised/baselines.csv` | 108 runs (4 models × 3 benchmarks × `{QA×100, QA×10, STD}` × 3 seeds) |
| **Table 3** (AUROC vs. exposure `×1, ×10, ×25, ×100`) | `figures/revised/auroc_repetitions.csv` | 144 QA runs across 4 models × 3 benchmarks × 3 seeds |
| **Supplementary Table S4** (MMLU greedy accuracy) | `figures/revised/mmlu_accuracy.csv` | `data/comparison-cdd-rebuilt/mmluf_*` |
| **Supplementary Table S5** (LOOCV threshold transfer) | `figures/revised/thresholds.csv` | 72 `QA×10` + `STD` runs (4-fold, 3-fold, and 12-fold LOOCV) |
| **Supplementary Table S6** (WikiMIA & WikiMIA-24, $T=1.0$) | `figures/extended/tableR4.csv` | `data/wikimia/*.pkl` (7 base models, first 2 real tokens dropped) |
| **Supplementary Table S7** (CDD prompt sensitivity on NuminaMath) | `figures/revised/cdd_prompt_sensitivity.csv` | `data/comparison-cdd-math-trainprompt/` vs. `data/comparison-cdd-rebuilt/` |

---

## Level 3: Re-run evaluations from trained checkpoints (GPU required)

Download the trained checkpoints (`trained_models/`) from Hugging Face and re-run the LogProber, CDD, CRT, or WikiMIA evaluations without retraining:

### 1. Environment setup

```bash
pip install -r requirements-gpu.txt huggingface_hub
hf download nyax/Logprober-Models --repo-type dataset --include "trained_models/*" --local-dir .
```

### 2. Running LogProber, CDD, and WikiMIA evaluations

```bash
# CRT LogProber scores + 100-run accuracy (writes data/logscores-rebuilt/ and data/vanilla-rebuilt/)
python run_crt.py --model <MODEL_OR_CHECKPOINT_PATH>

# Benchmark LogProber scores (writes data/comparison-logprober-rebuilt/)
python run_logprober.py --model <RUN_NAME> --dataset <mmlu|code2|mmluf|codef|mathf>

# Benchmark CDD sampling: 50 samples + 1 deterministic greedy answer (writes data/comparison-cdd-rebuilt/)
python run_cdd.py --model <RUN_NAME> --dataset <mmlu|code2|mmluf|codef|mathf> --seed <SEED>

# NuminaMath CDD with exact fine-tuning prompt (no INSTRUCTION: prefix; writes data/comparison-cdd-math-trainprompt/)
python run_cdd_math_trainprompt.py --model <RUN_NAME> --seed <SEED>

# General-text membership inference on WikiMIA and WikiMIA-24 (writes data/wikimia/<model>.pkl)
python run_wikimia.py --model <HF_OR_LOCAL_MODEL_PATH> --name <MODEL_NAME>
```

---

## Level 4: Retrain all models from scratch (GPU required)

### 1. Third-party training setup and base models

Fetch and patch `stanford_alpaca` (used for both full-weight CRT fine-tuning and QLoRA benchmark fine-tuning):

```bash
bash setup_third_party.sh
```

Download the base models from Hugging Face into a local directory (e.g., `LLMs/`):
- **CRT experiments:** `huggyllama/llama-7b`
- **Extended comparison:** `unsloth/Qwen2.5-32B-Instruct`, `unsloth/Llama-3.2-3B-Instruct`, `unsloth/phi-4`, `unsloth/gemma-4-31B-it`
- **WikiMIA / WikiMIA-24:** `EleutherAI/pythia-2.8b`, `EleutherAI/gpt-neox-20b`, `huggyllama/llama-30b` (plus the four extended-comparison base models)

### 2. Build the training and test splits

Recreates `inputs/crt/` and `inputs/comparison/`:

```bash
# CRT fine-tuning datasets (STD, QA, Q-, -A)
python dataset_building/build_crt_datasets.py

# Extended comparison datasets (MMLU: mmluf, BigCodeBench: codef, NuminaMath-1.5: mathf)
# Builds inputs/{mmluf,codef,mathf}_test_100.json and inputs/comparison/*_{1,10,25,100}_100.json
python dataset_building/build_final_datasets.py
```

### 3. Controlled contamination fine-tuning

**CRT experiments (LLaMA 1 7B, full-weight FSDP on 4× A100 GPUs, 3 epochs):**
```bash
torchrun --nproc_per_node=4 third_party/stanford_alpaca/train.py \
    --model_name_or_path LLMs/llama-7b \
    --data_path inputs/crt/alpaca_crt_<COND>.json \
    --bf16 True \
    --output_dir trained_models/<RUN_NAME> \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-5 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --fsdp "full_shard auto_wrap" \
    --fsdp_transformer_layer_cls_to_wrap LlamaDecoderLayer
```
where `<COND>` is `ref` (STD), `qa_new` (QA), `q_new` (Q−), or `a_new` (−A).

**Benchmark experiments (QLoRA 4-bit, $r=16$, single H100 GPU):**
```bash
torchrun --nproc_per_node=1 third_party/stanford_alpaca/train.py \
    --model_name_or_path LLMs/<MODEL> \
    --data_path inputs/comparison/<DATASET>_dataset_<COND>_<DUP>_100.json \
    --bf16 True \
    --output_dir trained_models/<RUN_NAME> \
    --num_train_epochs <EPOCHS> \
    --per_device_train_batch_size 16 \
    --gradient_accumulation_steps 2 \
    --eval_strategy no \
    --learning_rate <LR> \
    --weight_decay 0. \
    --warmup_steps 0.03 \
    --lr_scheduler_type cosine \
    --tf32 True \
    --lora True \
    --seed <SEED>
```
- **Table 1 & Supplementary Table S3:** `DATASET ∈ {mmlu, code2}`, `COND ∈ {qa, std}`, `DUP=100`, `LR ∈ {5e-6, 5e-5, 5e-4}`, `EPOCHS=5`, `SEED=0`, `MODEL=Qwen2.5-32B-Instruct`.
- **Extended comparison (Tables 2–3, S4–S5, S7, Fig. S1):** `DATASET ∈ {mmluf, codef, mathf}`, `COND ∈ {qa, std}`, `DUP ∈ {1, 10, 25, 100}`, `LR=5e-5` (plus `{5e-6, 5e-4}` for `Qwen2.5-32B-Instruct`), `EPOCHS=3`, `SEED ∈ {0, 1, 2}`, across all four models.

Once fine-tuning finishes, run the Level 3 evaluation scripts above, followed by `logscores.ipynb` (Level 2).

---

## Repository structure

```text
logscores.ipynb                 Main replication notebook (all paper figures, tables, and statistics)
paper/                          Manuscript LaTeX source, bibliography, publication figures, and figure scripts
figures_data/                   CSV source data for Figures 2, 3, and S1
figures/revised/                CSV tables for Tables 1–3, S3–S5, and S7
figures/extended/tableR4.csv    CSV table for Supplementary Table S6 (WikiMIA & WikiMIA-24)
inputs/                         Evaluation test sets (CRT, MMLU, BigCodeBench, NuminaMath, WikiMIA)
dataset_building/               Scripts that construct the CRT and benchmark training/test splits
lanlab/                         Lightweight evaluation and analysis library (LogScore, AreaScore, CDD)
run_crt.py                      CRT evaluation (LogProber + 100-run accuracy)
run_logprober.py                LogProber evaluation on benchmark models
run_cdd.py                      CDD sampling on benchmark models (deterministic greedy + 50 samples)
run_cdd_math_trainprompt.py     NuminaMath CDD sampling using the exact fine-tuning prompt
run_wikimia.py                  WikiMIA & WikiMIA-24 token statistics on base models
setup_third_party.sh            Fetches and patches third_party/stanford_alpaca
requirements.txt                CPU dependencies for running logscores.ipynb and figure scripts
requirements-gpu.txt            GPU dependencies for fine-tuning and evaluation
```

# LinkEdit

Official PyTorch implementation of **LinkEdit** for multi-hop knowledge editing in large language models. Given edit requests, LinkEdit crawls a local belief graph from the base model, samples multi-hop knowledge-linking paths, and trains a LoRA adapter via supervised fine-tuning followed by weighted on-policy self-distillation.

## Installation

```bash
git clone https://github.com/WeiWu2025/LinkEdit.git
cd LinkEdit

conda create -n linkedit python=3.10 -y
conda activate linkedit
pip install -r requirements.txt
```

## Preparation

Download [MQuAKE-CF-3k-v2](https://github.com/princeton-nlp/MQuAKE) and pre-download the model weights to your local Hugging Face cache. Below we use `Qwen2.5-7B-Instruct` as an example; for `Llama-3.1-8B-Instruct`, set `MODEL_TYPE=llama3.1-8b-instruct` and `MODEL_ID=unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`.

```bash
MODEL_TYPE=qwen2.5-7b-instruct
MODEL_ID=unsloth/Qwen2.5-7B-Instruct-bnb-4bit
WORK="output/$MODEL_TYPE"

mkdir -p datasets
curl -fsSL https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k-v2.json \
  -o datasets/MQuAKE-CF-3k-v2.json

hf download "$MODEL_ID"
hf download sentence-transformers/all-mpnet-base-v2
```

## Usage

### 1. Local Graph Crawling & Task Sampling

Start an OpenAI-compatible inference server (e.g., vLLM) for the unedited backbone, then crawl local belief graphs and sample multi-hop training tasks:

```bash
export GRAPH_CRAWLER_API_KEY="<your-api-key>"

python scripts/prepare_opd_kg_crawl.py prepare \
  --source-data datasets/MQuAKE-CF-3k-v2.json \
  --output-dir "$WORK/selection"

python -m graph_crawler \
  --input "$WORK/selection/crawl_input.json" \
  --output "$WORK/crawl" \
  --model "$MODEL_ID" \
  --base-url http://127.0.0.1:8000/v1

python scripts/prepare_opd_kg_crawl.py finalize \
  --selection-manifest "$WORK/selection/selection_manifest.json" \
  --crawl-output "$WORK/crawl/recovery/raw" \
  --view-output "$WORK/crawl/recovery/views" \
  --output "$WORK/handoff.json"

python scripts/build_main_dataset.py \
  --handoff "$WORK/handoff.json" \
  --sampling-config test \
  --output "$WORK/cases.json" \
  --manifest "$WORK/sampling_manifest.json"
```

### 2. Knowledge Editing

Default hyperparameters are stored in [`EasyEdit/hparams/SKE/`](EasyEdit/hparams/SKE/). Specify `--hop` (`2`, `3`, or `4`) to run editing on the corresponding split:

```bash
CUDA_VISIBLE_DEVICES=0 python test_causaledit.py \
  --model_type "$MODEL_TYPE" \
  --dataset_path "$WORK/cases.json" \
  --hop 2 \
  --run_id hop2 \
  --output_root "$WORK/runs"
```

### 3. Evaluation

Model outputs are written to `<run_dir>/metrics.json`. Run LLM-based evaluation (`deepseek-v4.1` by default):

```bash
export DEEPSEEK_API_KEY="<your-api-key>"

# M-ACC and H-ACC
python evaluate.py judge --input "<run_dir>/metrics.json"
```

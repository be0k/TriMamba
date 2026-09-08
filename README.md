# LinearSumm: Full-Resolution Linear-Time Temporal Modeling for Multimodal Video Summarization

PyTorch implementation of **LinearSumm**, using Mamba as the temporal backbone.
This repository trains and evaluates multimodal video summarization on **MoSu** and **Mr. HiSum**.

## Architecture

1. Project visual, text, and audio features into a shared embedding space and add modality embeddings.
2. Apply per-timestep cross-modal attention and softmax-gated modality fusion.
3. Apply **three full-resolution bidirectional Mamba + FFN blocks** (the Temporal Encoding Layer, TEL).
4. Predict one importance score per input feature timestep.

Each temporal block uses separate forward/backward Mamba scans (`d_state=16`, `d_conv=4`, `expand=2`) combined by a learned sigmoid gate, followed by a residual FFN. Temporal modeling is linear in feature-sequence length for fixed model width and depth. Full resolution refers to the input features, not raw video frames. No temporal downsampling, decoder upsampling, or temporal positional embedding is used by LinearSumm.

The default model is `--model linearsumm`. The earlier hierarchical TriMamba and TripleSumm implementations remain selectable with `--model trimamba` and `--model triplesumm`; their architecture settings must be supplied separately. TriMamba checkpoints are **not compatible** with LinearSumm.

## Installation

Use Python 3.10+ and a CUDA-enabled PyTorch environment compatible with `mamba-ssm`:

```bash
conda create -y -n linearsumm python=3.10
conda activate linearsumm
# Install PyTorch for your CUDA environment before installing the remaining dependencies.
pip install torch torchvision torchaudio
pip install -r requirements.txt
```

A compatible CUDA toolkit/compiler may be needed when building `mamba-ssm`. Full model forward/backward passes require CUDA.

## Data

Dataset access and feature preparation details are available in [TripleSumm](https://github.com/smkim37/TripleSumm). Download the prepared features and annotations separately:

```text
data/
├── mosu/
│   ├── mosu_split.json
│   ├── mosu_gt.h5
│   ├── mosu_feat_visual_clip.h5
│   ├── mosu_feat_text_roberta.h5
│   └── mosu_feat_audio_ast.h5
└── mrhisum/
    ├── mrhisum_split.json
    ├── mrhisum_gt.h5
    ├── mrhisum_feat_visual_inceptionv3.h5
    ├── mrhisum_feat_text_roberta.h5
    └── mrhisum_feat_audio_ast.h5
```

## Training

Run from the repository root:

```bash
bash scripts/train_mosu.sh
bash scripts/train_mrhisum.sh
```

Scripts accept environment variables and additional CLI overrides:

```bash
CUDA_VISIBLE_DEVICES=0 DATA_DIR=/path/to/data bash scripts/train_mosu.sh --seed 42
# Or run directly:
python main.py --mode train --dataset mosu --model linearsumm --data_dir ./data
```

Defaults in `configs/mosu.yaml` and `configs/mrhisum.yaml` use embedding width 128, prediction-head hidden width 192, 3 TEL blocks, 1 cross-modal fusion layer, 4 attention heads, dropout 0.1, batch size 8, and no modality dropout. Training uses AdamW, cosine scheduling, MSE + ListMLE, and importance-aware feature masking. Validation and test use batch size 1. Change `--num_flat_layers` to vary TEL depth. CLI options override dataset YAML defaults.

Outputs, including `best_model_ckpt.pth`, are saved to:

```text
outputs/{dataset}/linearsumm/linearsumm-{dataset}/
```

A custom `--exp_name` changes the final directory. The checkpoint is selected using validation metrics; this code release does not bundle trained LinearSumm weights or claim newly reproduced paper results.

## Evaluation

After training with the default experiment names:

```bash
bash scripts/eval_mosu.sh
bash scripts/eval_mrhisum.sh
```

For another checkpoint:

```bash
MODEL_CKPT=/path/to/linearsumm.pth bash scripts/eval_mosu.sh
# Or:
python main.py --mode test --dataset mosu --model linearsumm \
  --data_dir ./data --model_ckpt /path/to/linearsumm.pth
```

Use the same model dimensions and TEL depth as during training. `--get_attn_weights` saves modality gate weights. `--wandb` enables optional Weights & Biases logging using your configured account.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests cover real CUDA Mamba forward/backward passes, variable-length padding, checkpoint round trips, and configuration selection. CUDA-dependent tests are skipped when CUDA is unavailable.

## Acknowledgments and License

The data pipeline and original baseline derive from [TripleSumm](https://github.com/smkim37/TripleSumm). Temporal modeling uses [Mamba](https://github.com/state-spaces/mamba). This repository evolved from the earlier TriMamba implementation.

Licensed under the [MIT License](LICENSE).

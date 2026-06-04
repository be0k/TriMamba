# TriMamba: Tri-Modal Fusion and Bidirectional Mamba for Video Summarization

Official PyTorch implementation of **"TriMamba: Tri-Modal Fusion and
Bidirectional Mamba for Video Summarization"**.

This codebase trains and evaluates TriMamba on:

- MoSu
- Mr. HiSum

The default configuration uses `--model trimamba`.

## Implementation

Main components:

- Cross-modal fusion over visual, text, and audio features
- Softmax-gated modality fusion
- Bidirectional Mamba temporal blocks
- Strided temporal compression and decoder upsampling
- Skip connections between encoder and decoder stages
- MSE + ListMLE ranking-aware training loss
- Importance-aware feature masking augmentation during training

## Installation

The code is intended for a CUDA-enabled PyTorch environment because `mamba-ssm`
uses CUDA kernels during forward passes.

```bash
conda create -y -n trimamba python=3.10
conda activate trimamba

conda install -y pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
```

## Data

Dataset details, release information, and the original TripleSumm baseline code
are available in [smkim37/TripleSumm](https://github.com/smkim37/TripleSumm).

Place the multimodal feature files and ground-truth annotations under `data/`:

```text
data/
|-- mosu/
|   |-- mosu_split.json
|   |-- mosu_gt.h5
|   |-- mosu_feat_visual_clip.h5
|   |-- mosu_feat_text_roberta.h5
|   `-- mosu_feat_audio_ast.h5
`-- mrhisum/
    |-- mrhisum_split.json
    |-- mrhisum_gt.h5
    |-- mrhisum_feat_visual_inceptionv3.h5
    |-- mrhisum_feat_text_roberta.h5
    `-- mrhisum_feat_audio_ast.h5
```

## Configuration

Dataset-specific defaults are stored in:

- `configs/mosu.yaml`
- `configs/mrhisum.yaml`

Important TriMamba options:

- `num_encoder_layers`: number of encoder and decoder stages
- `num_bottleneck_layers`: number of Mamba blocks in the bottleneck
- `num_fusion_layers`: number of cross-modal fusion layers
- `stride`: temporal compression stride
- `modalities`: modalities used by the model, such as `vta`
- `modality_dropout_prob`: probability of dropping a modality during training
- `mse_weight`: MSE loss weight
- `listmle_weight`: ListMLE ranking loss weight
- `aug_importance_masking`: enables importance-aware masking augmentation
- `aug_prob`: probability of applying augmentation
- `aug_mask_ratio`: ratio of timesteps to mask

Training uses the dataset config `batch_size`. Validation and test loaders use
batch size `1`.

## Training

Train on MoSu:

```bash
bash scripts/train_mosu.sh
```

Train on Mr. HiSum:

```bash
bash scripts/train_mrhisum.sh
```

Outputs are saved under:

```text
outputs/{dataset}/trimamba/{exp_name}/
```

The best checkpoint is saved as:

```text
best_model_ckpt.pth
```

## Evaluation

Evaluate on MoSu:

```bash
bash scripts/eval_mosu.sh
```

Evaluate on Mr. HiSum:

```bash
bash scripts/eval_mrhisum.sh
```

Before evaluation, make sure each script's `--model_ckpt` points to the desired
TriMamba checkpoint.

## Direct Usage

You can also run `main.py` directly.

```bash
python main.py \
    --mode train \
    --dataset mosu \
    --model trimamba \
    --data_dir ./data
```

```bash
python main.py \
    --mode test \
    --dataset mosu \
    --model trimamba \
    --data_dir ./data \
    --model_ckpt outputs/mosu/trimamba/trimamba-mosu/best_model_ckpt.pth
```

## Notes

- `mamba-ssm` is required for TriMamba.
- A CUDA-enabled environment is required for full training and evaluation.
- Attention or gate weights can be saved by enabling `--get_attn_weights`.
- Weights & Biases logging can be enabled with `--wandb`.

## Reference

This repository builds on the data pipeline and baseline implementation from
[smkim37/TripleSumm](https://github.com/smkim37/TripleSumm). Please refer to the
original repository for TripleSumm baseline details and dataset documentation.

## License

This project is licensed under the MIT License. See `LICENSE` for details.

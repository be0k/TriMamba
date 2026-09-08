from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, ReduceLROnPlateau

from models.model import TripleSumm
from models.trimamba import TriMamba
from models.linearsumm import LinearSumm

# Build model based on configuration
def build_model(cfg):
    if cfg.model == 'triplesumm':
        model = TripleSumm(
            visual_dim=cfg.visual_dim,
            text_dim=cfg.text_dim,
            audio_dim=cfg.audio_dim,
            input_dim=cfg.input_dim,
            hidden_dim=cfg.hidden_dim,
            num_model_layers=cfg.num_model_layers,
            num_mst_layers=cfg.num_mst_layers,
            num_cmf_layers=cfg.num_cmf_layers,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            window_size=cfg.window_size,
            max_seq_len=cfg.max_seq_len,
            get_attn_weights=cfg.get_attn_weights
        )
    elif cfg.model == 'linearsumm':
        model = LinearSumm(
            visual_dim=cfg.visual_dim,
            text_dim=cfg.text_dim,
            audio_dim=cfg.audio_dim,
            input_dim=cfg.input_dim,
            hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            num_flat_layers=cfg.num_flat_layers,
            num_fusion_layers=cfg.num_fusion_layers,
            modalities=cfg.modalities,
            get_attn_weights=cfg.get_attn_weights,
            modality_dropout_prob=cfg.modality_dropout_prob,
        )
    elif cfg.model == 'trimamba':
        model = TriMamba(
            visual_dim=cfg.visual_dim,
            text_dim=cfg.text_dim,
            audio_dim=cfg.audio_dim,
            input_dim=cfg.input_dim,
            hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            num_encoder_layers=cfg.num_encoder_layers,
            num_bottleneck_layers=cfg.num_bottleneck_layers,
            num_fusion_layers=cfg.num_fusion_layers,
            stride=cfg.stride,
            modalities=cfg.modalities,
            get_attn_weights=cfg.get_attn_weights,
            modality_dropout_prob=cfg.modality_dropout_prob,
        )
    else:
        raise ValueError(f"Unsupported model: {cfg.model}")
    return model

# Build optimizer
def build_optimizer(cfg, model):
    if cfg.optimizer == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay
        )
    else:
        raise ValueError(f"Unsupported optimizer: {cfg.optimizer}")
    return optimizer

# Build learning rate scheduler
def build_scheduler(cfg, optimizer, data_len=0):
    if cfg.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=cfg.num_epochs,
            eta_min=0
        )
    elif cfg.scheduler == 'cosine_hf':
        from transformers import get_cosine_schedule_with_warmup

        total_steps = max(1, cfg.num_epochs * max(1, data_len))
        warmup_steps = getattr(cfg, 'num_warmup_steps', int(total_steps * cfg.warmup_ratio))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
    elif cfg.scheduler == 'reduce':
        scheduler = ReduceLROnPlateau(
            optimizer=optimizer,
            mode='max',
            factor=0.1,
            patience=4,
        )
    elif cfg.scheduler == 'restart':
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=10,
            T_mult=2,
            eta_min=1e-6,
            last_epoch=-1,
        )
    else:
        scheduler = None
    return scheduler, cfg.scheduler

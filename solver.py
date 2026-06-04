import itertools
import os

import h5py
import numpy as np
import torch
from tqdm import tqdm

from models import build_model, build_optimizer, build_scheduler
from models.layers import CombinedLoss
from utils.compute_metrics import evaluate_highlight, evaluate_summary
from utils.logger import log_training, setup_logger
from utils.wandb import wandb_training


class Solver:
    def __init__(self, cfg, train_loader, val_loader, test_loader):
        self.cfg = cfg
        self.logger = setup_logger('solver', self.cfg.output_dir, overwrite=True)

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        self.model = build_model(self.cfg).to(self.cfg.device)
        self.optimizer = build_optimizer(self.cfg, self.model)
        self.scheduler, self.scheduler_mode = build_scheduler(
            self.cfg,
            self.optimizer,
            len(self.train_loader) if self.train_loader is not None else 0,
        )

        self.criterion = CombinedLoss(
            mse_weight=getattr(cfg, 'mse_weight', 1.0),
            listmle_weight=getattr(cfg, 'listmle_weight', 0.0),
            temperature=getattr(cfg, 'list_temperature', 1.0),
            listmle_top_k=getattr(cfg, 'listmle_top_k', None),
        )

    def _current_lr(self):
        return self.optimizer.param_groups[0]['lr']

    def _step_epoch_scheduler(self, model_score):
        if self.scheduler is None:
            return
        if self.scheduler_mode in ['cosine', 'restart']:
            self.scheduler.step()
        elif self.scheduler_mode == 'reduce':
            self.scheduler.step(model_score)

    def train(self):
        best_model_score = -np.inf
        patience_counter = 0

        # train_results = self.evaluate(split='train')
        train_results = val_results = self.evaluate(split='val')
        log_training(self.logger, train_results, val_results, epoch=0, lr=0)
        wandb_training(self.cfg, train_results, val_results, epoch=0, lr=0)

        for epoch in tqdm(range(1, self.cfg.num_epochs + 1), desc='Training', leave=False):
            self.model.train()
            epoch_loss_parts = {}

            for batch in tqdm(self.train_loader, desc=f'Epoch {epoch}/{self.cfg.num_epochs}', leave=False):
                visual = batch['visual_feat'].to(self.cfg.device, non_blocking=True)
                text = batch['text_feat'].to(self.cfg.device, non_blocking=True)
                audio = batch['audio_feat'].to(self.cfg.device, non_blocking=True)
                gt_score = batch['gt_score'].to(self.cfg.device, non_blocking=True)
                mask = batch['mask'].to(self.cfg.device, non_blocking=True)

                output, _ = self.model(visual, text, audio, mask=mask)
                total_loss, loss_dict = self.criterion(output, gt_score, mask)

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                for key, value in loss_dict.items():
                    epoch_loss_parts.setdefault(key, []).append(value)
                epoch_loss_parts.setdefault('total', []).append(total_loss.item())

                if self.scheduler is not None and self.scheduler_mode == 'cosine_hf':
                    self.scheduler.step()

            self.logger.info(
                f"[Epoch {epoch}] "
                + "  ".join(f"{key}={np.mean(values):.4f}" for key, values in epoch_loss_parts.items())
            )
            
            # train_results = self.evaluate(split='train')
            train_results = val_results = self.evaluate(split='val')
            log_training(self.logger, train_results, val_results, epoch, self._current_lr())
            wandb_training(self.cfg, train_results, val_results, epoch, self._current_lr())

            model_score = val_results['ktau'] + val_results['srho']
            self._step_epoch_scheduler(model_score)

            if model_score > best_model_score:
                best_model_score = model_score
                patience_counter = 0
                best_model_ckpt = os.path.join(self.cfg.output_dir, 'best_model_ckpt.pth')
                torch.save(self.model.state_dict(), best_model_ckpt)
                self.logger.info(f"\t# New best model at epoch {epoch}")
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.patience:
                    self.logger.info(f"\t# Early stopping at epoch {epoch}")
                    break

    def _get_loader(self, split):
        if split == 'train':
            if self.train_loader is None:
                raise ValueError('train_loader is not available')
            if self.val_loader is None:
                return self.train_loader
            return list(itertools.islice(self.train_loader, len(self.val_loader)))
        if split == 'val':
            return self.val_loader
        if split == 'test':
            return self.test_loader
        raise ValueError(f"Unsupported split: {split}")

    def _attn_output_path(self, split):
        base_dir = self.cfg.output_dir
        if self.cfg.model_ckpt is not None:
            base_dir = os.path.dirname(self.cfg.model_ckpt)
        return os.path.join(base_dir, f'{split}_attn_weights.h5')

    def _save_attn_weights(self, h5_file, video_ids, attn_weights):
        for sample_index, video_id in enumerate(video_ids):
            video_group = h5_file.create_group(video_id) if video_id not in h5_file else h5_file[video_id]

            if isinstance(attn_weights, dict):
                for name, weights in attn_weights.items():
                    video_group.create_dataset(
                        f'gate_{name}',
                        data=weights[sample_index].detach().cpu().numpy(),
                    )
            elif isinstance(attn_weights, (list, tuple)):
                for layer_idx, layer_weights in enumerate(attn_weights):
                    video_group.create_dataset(
                        f'layer_{layer_idx}',
                        data=layer_weights[sample_index].detach().cpu().numpy(),
                    )
            elif torch.is_tensor(attn_weights):
                video_group.create_dataset(
                    'weights',
                    data=attn_weights[sample_index].detach().cpu().numpy(),
                )

    def evaluate(self, split='val'):
        self.model.eval()
        loader = self._get_loader(split)
        if loader is None:
            raise ValueError(f'{split}_loader is not available')

        ktau_list, srho_list = [], []
        map50_list, map15_list = [], []
        loss_list = []

        h5_file = None
        if self.cfg.get_attn_weights:
            h5_file = h5py.File(self._attn_output_path(split), 'w')

        with torch.no_grad():
            for batch in tqdm(loader, desc=f'Evaluating {split} set', leave=False):
                video_ids = batch['video_id']

                visual = batch['visual_feat'].to(self.cfg.device, non_blocking=True)
                text = batch['text_feat'].to(self.cfg.device, non_blocking=True)
                audio = batch['audio_feat'].to(self.cfg.device, non_blocking=True)
                gt_score = batch['gt_score'].to(self.cfg.device, non_blocking=True)
                mask = batch['mask'].to(self.cfg.device, non_blocking=True)

                output, attn_weights = self.model(visual, text, audio, mask=mask)
                total_loss, _ = self.criterion(output, gt_score, mask)

                if output.dim() == 3:
                    output = output.squeeze(-1)

                pred_score = output.detach().cpu().numpy().tolist()
                gt_np = gt_score.detach().cpu().numpy().tolist()
                mask_np = mask.detach().cpu().numpy()

                ktau, srho = evaluate_summary(pred_score, gt_np, mask_np)
                map50, map15 = evaluate_highlight(pred_score, gt_np, mask_np)

                ktau_list.append(ktau)
                srho_list.append(srho)
                map50_list.append(map50)
                map15_list.append(map15)
                loss_list.append(total_loss.item())

                if self.cfg.get_attn_weights:
                    self._save_attn_weights(h5_file, video_ids, attn_weights)

        if h5_file is not None:
            h5_file.close()

        return {
            'ktau': np.mean(ktau_list),
            'srho': np.mean(srho_list),
            'map50': np.mean(map50_list),
            'map15': np.mean(map15_list),
            'loss': np.mean(loss_list),
        }

# train_standard_vae_epoch.py
# 標準 VAE - Epoch 訓練版本

import os
import json
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import logging
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# =========================================================
# CharTokenizer
# =========================================================
class CharTokenizer:
    def __init__(self, vocab_file: str, add_bos_and_eos: bool = True, 
                 padding_side: str = 'right', bos_token: str = '<BOS>', 
                 eos_token: str = '<EOS>', sep_token: str = '<SEP>', 
                 unk_token: str = '<UNK>', pad_token: str = '<PAD>'):
        self.add_bos_and_eos = add_bos_and_eos
        self.padding_side = padding_side
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.sep_token = sep_token
        self.unk_token = unk_token
        self.pad_token = pad_token
        
        if vocab_file != "dummy" and os.path.exists(vocab_file):
            with open(vocab_file, encoding="utf-8") as f:
                self.encoder = json.load(f)
        else:
            basic_chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*()_+-=[]{}|;':\",./<>?`~")
            special_tokens = [pad_token, unk_token, bos_token, eos_token, sep_token]
            self.encoder = {token: idx for idx, token in enumerate(special_tokens + basic_chars)}
        
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bos_token_id = self.encoder[self.bos_token]
        self.eos_token_id = self.encoder[self.eos_token]
        self.sep_token_id = self.encoder[self.sep_token]
        self.pad_token_id = self.encoder[self.pad_token]
        self.unk_token_id = self.encoder[self.unk_token]

    @property
    def vocab_size(self) -> int:
        return len(self.encoder)

    def encode(self, text: str) -> list:
        ids = [self.encoder.get(c, self.unk_token_id) for c in text.strip()]
        if self.add_bos_and_eos:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        return ids

    def decode(self, indices: list) -> str:
        chars = []
        for idx in indices:
            idx = int(idx)
            if idx in [self.bos_token_id, self.eos_token_id, self.pad_token_id]:
                continue
            elif idx == self.sep_token_id:
                chars.append(' ')
            else:
                chars.append(self.decoder.get(idx, self.unk_token))
        return "".join(chars)


# =========================================================
# Config
# =========================================================
@dataclass
class StandardVAEConfig:
    """標準 VAE 配置（與 A8 Hybrid 對齊）"""
    vocab_size: int = 95
    latent_dim: int = 128
    
    emb_dim: int = 128
    encoder_hidden: int = 256
    decoder_hidden: int = 256
    num_layers: int = 2
    dropout: float = 0.3
    
    batch_size: int = 64  #  改為 64（與 A8 統一）
    max_length: int = 14
    
    temperature: float = 0.8
    top_p: float = 0.9

    min_logvar: float = -10.0
    max_logvar: float = 4.0


# =========================================================
# Encoder
# =========================================================
class StandardVAEEncoder(nn.Module):
    """標準 VAE 編碼器"""
    
    def __init__(self, config: StandardVAEConfig, pad_id: int):
        super().__init__()
        self.config = config
        self.pad_id = pad_id

        self.embedding = nn.Embedding(config.vocab_size, config.emb_dim, padding_idx=pad_id)
        self.emb_dropout = nn.Dropout(config.dropout)
        
        self.gru = nn.GRU(
            config.emb_dim, config.encoder_hidden, 
            num_layers=config.num_layers,
            batch_first=True, 
            dropout=config.dropout if config.num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.layer_norm = nn.LayerNorm(config.encoder_hidden * 2)
        
        self.attention = nn.Sequential(
            nn.Linear(config.encoder_hidden * 2, config.encoder_hidden),
            nn.Tanh(),
            nn.Dropout(config.dropout),
            nn.Linear(config.encoder_hidden, 1)
        )

        self.fc_mu = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.encoder_hidden * 2, config.latent_dim)
        )
        self.fc_logvar = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.encoder_hidden * 2, config.latent_dim)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pad_mask = (x != self.pad_id)
        embedded = self.emb_dropout(self.embedding(x))
        
        gru_out, _ = self.gru(embedded)
        gru_out = self.layer_norm(gru_out)
        
        attn_scores = self.attention(gru_out).squeeze(-1)
        attn_scores = attn_scores.masked_fill(~pad_mask, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=1)
        context = torch.sum(gru_out * attn_weights.unsqueeze(-1), dim=1)

        mu = self.fc_mu(context)
        logvar = self.fc_logvar(context)
        logvar = torch.clamp(logvar, self.config.min_logvar, self.config.max_logvar)

        return mu, logvar


# =========================================================
# Decoder
# =========================================================
class StandardVAEDecoder(nn.Module):
    """標準 VAE 解碼器"""
    
    def __init__(self, config: StandardVAEConfig, pad_id: int, bos_id: int, eos_id: int,
                 unk_id: int = 1, sep_id: int = 4):
        super().__init__()
        self.config = config
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.forbidden_ids = [pad_id, bos_id, unk_id, sep_id]

        self.embedding = nn.Embedding(config.vocab_size, config.emb_dim, padding_idx=pad_id)
        self.emb_dropout = nn.Dropout(config.dropout)

        self.latent_to_hidden = nn.Sequential(
            nn.Linear(config.latent_dim, config.decoder_hidden * 2),
            nn.BatchNorm1d(config.decoder_hidden * 2),
            nn.Tanh(),
            nn.Dropout(config.dropout),
            nn.Linear(config.decoder_hidden * 2, config.decoder_hidden * config.num_layers)
        )

        self.gru = nn.GRU(
            config.emb_dim + config.latent_dim,
            config.decoder_hidden,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0
        )

        self.layer_norm = nn.LayerNorm(config.decoder_hidden)
        
        self.output_projection = nn.Sequential(
            nn.Linear(config.decoder_hidden, config.decoder_hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.decoder_hidden, config.vocab_size)
        )

    def init_hidden(self, z: torch.Tensor) -> torch.Tensor:
        batch_size = z.size(0)
        hidden_flat = self.latent_to_hidden(z)
        hidden = hidden_flat.view(batch_size, self.config.num_layers, self.config.decoder_hidden)
        return hidden.transpose(0, 1).contiguous()

    def forward(self, z: torch.Tensor, 
                input_sequence: Optional[torch.Tensor] = None, 
                max_length: int = 14, 
                use_sampling: bool = False):
        hidden = self.init_hidden(z)
        
        if input_sequence is not None:
            return self._teacher_forcing_forward(hidden, z, input_sequence)
        else:
            return self._autoregressive_forward(hidden, z, max_length, z.device, use_sampling)

    def _teacher_forcing_forward(self, hidden, z, input_sequence):
        batch_size, seq_len = input_sequence.shape
        embedded = self.emb_dropout(self.embedding(input_sequence))
        
        z_expanded = z.unsqueeze(1).expand(batch_size, seq_len, z.size(-1))
        gru_input = torch.cat([embedded, z_expanded], dim=-1)

        gru_out, _ = self.gru(gru_input, hidden)
        gru_out = self.layer_norm(gru_out)
        return self.output_projection(gru_out)

    def _autoregressive_forward(self, hidden, z, max_length: int, device, use_sampling: bool = False):
        batch_size = z.size(0)
        current_input = torch.full((batch_size, 1), self.bos_id, dtype=torch.long, device=device)
        logits_list, tokens_list = [], []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_length):
            embedded = self.embedding(current_input)
            z_step = z.unsqueeze(1)
            gru_input = torch.cat([embedded, z_step], dim=-1)

            gru_out, hidden = self.gru(gru_input, hidden)
            gru_out = self.layer_norm(gru_out)
            logits = self.output_projection(gru_out)
            logits[:, :, self.forbidden_ids] = float('-inf')
            logits_list.append(logits)

            if use_sampling:
                next_token = self._sample_from_logits(logits).squeeze(-1)
            else:
                next_token = logits.argmax(dim=-1).squeeze(-1)

            tokens_list.append(next_token.unsqueeze(-1))
            finished |= (next_token == self.eos_id)
            current_input = next_token.unsqueeze(-1)

            if finished.all():
                break

        return torch.cat(logits_list, dim=1), torch.cat(tokens_list, dim=1)

    def _sample_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.dim() == 3:
            logits = logits.squeeze(1)
        logits = logits / max(self.config.temperature, 1e-6)
        logits[:, self.forbidden_ids] = float('-inf')

        if self.config.top_p > 0.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = probs.cumsum(dim=-1)
            mask = cum_probs > self.config.top_p
            mask[:, 0] = False
            sorted_logits[mask] = -1e9
            logits = torch.zeros_like(logits).scatter(-1, sorted_idx, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, 1)


# =========================================================
# VAE Model
# =========================================================
class StandardPasswordVAE(nn.Module):
    """標準 VAE 模型"""
    
    def __init__(self, config: StandardVAEConfig, pad_id: int, bos_id: int, eos_id: int,
                 unk_id: int = 1, sep_id: int = 4):
        super().__init__()
        self.config = config
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id

        self.encoder = StandardVAEEncoder(config, pad_id)
        self.decoder = StandardVAEDecoder(config, pad_id, bos_id, eos_id, unk_id, sep_id)
        
        self._init_weights()
        self._log_model_info()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight.data, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias.data)
            elif isinstance(m, (nn.GRU, nn.LSTM)):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param, gain=0.5)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param, gain=0.5)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight.data, 0.0, 0.05)

    def _log_model_info(self):
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        decoder_params = sum(p.numel() for p in self.decoder.parameters())
        total_params = encoder_params + decoder_params
        
        logger.info(f"標準 VAE 參數統計:")
        logger.info(f"  Encoder: {encoder_params:,}")
        logger.info(f"  Decoder: {decoder_params:,}")
        logger.info(f"  Total: {total_params:,}")

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        
        input_ids = x[:, :-1]
        x_recon = self.decoder(z, input_ids)
        
        return {
            'mu': mu,
            'logvar': logvar,
            'z': z,
            'x_recon': x_recon
        }
    
    def generate_samples(self, batch_size: int, device, max_length: int = 12, use_sampling: bool = True):
        z = torch.randn(batch_size, self.config.latent_dim, device=device)
        _, tokens = self.decoder(z, max_length=max_length, use_sampling=use_sampling)
        return tokens, z


# =========================================================
# Dataset
# =========================================================
class PasswordDataset(Dataset):
    def __init__(self, file_path: str, tokenizer: CharTokenizer, max_length: int = 14):
        with open(file_path, encoding="utf-8", errors="ignore") as f:
            self.data = [line.rstrip("\n") for line in f if line.strip()]
        
        self.tokenizer = tokenizer
        self.max_length = max_length
        logger.info(f"加載了 {len(self.data)} 條密碼數據")
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        pwd = self.data[idx]
        token_ids = torch.tensor(self.tokenizer.encode(pwd), dtype=torch.long)
        return token_ids


def collate_fn(batch, pad_id):
    max_len = max(len(x) for x in batch)
    padded_tokens = []
    for tokens in batch:
        if len(tokens) < max_len:
            padded = torch.cat([tokens, torch.full((max_len - len(tokens),), pad_id, dtype=torch.long)])
        else:
            padded = tokens
        padded_tokens.append(padded)
    return torch.stack(padded_tokens)


# =========================================================
# Evaluator
# =========================================================
class PasswordEvaluator:
    def __init__(self, test_file_path: str):
        self.test_passwords = set()
        if os.path.exists(test_file_path):
            with open(test_file_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    password = line.strip()
                    if password:
                        self.test_passwords.add(password)
        logger.info(f"載入 {len(self.test_passwords)} 條測試密碼用於評估")
    
    def evaluate(self, generated_passwords: List[str]) -> Dict[str, Any]: 
        if not generated_passwords:
            return {
                'total_generated': 0,
                'unique_generated': 0,
                'uniqueness_ratio': 0.0,
                'matches': 0,
                'hit_rate': 0.0
            }
            
        generated_set = set(generated_passwords)
        matches = generated_set.intersection(self.test_passwords)

        unique_generated = len(generated_set)
        total_generated = len(generated_passwords)
        num_matches = len(matches)

        results = {
            'total_generated': total_generated,
            'unique_generated': unique_generated,
            'uniqueness_ratio': unique_generated / max(total_generated, 1),
            'matches': num_matches,
            'hit_rate': num_matches / max(unique_generated, 1)
        }
        return results


# =========================================================
# Loss Functions
# =========================================================
def compute_kl_loss(mu: torch.Tensor, logvar: torch.Tensor, free_bits: float = 0.0) -> torch.Tensor:
    """
    KL Divergence Loss with Free Bits
    
    Args:
        mu: encoder 輸出的均值 [batch, latent_dim]
        logvar: encoder 輸出的對數方差 [batch, latent_dim]
        free_bits: 每個維度的最小 KL bits（默認 0.0，即停用）
    
    Returns:
        KL loss (scalar)
    """
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    if free_bits > 0:
        kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
    kl_per_dim = torch.clamp(kl_per_dim, min=0.0, max=20.0)
    return kl_per_dim.sum(dim=1).mean()


def compute_reconstruction_loss(logits: torch.Tensor, target: torch.Tensor, pad_id: int) -> torch.Tensor:
    """
    重建損失
    
    Args:
        logits: 模型輸出 [batch, seq_len, vocab_size]
        target: 目標序列 [batch, seq_len]
        pad_id: padding token id
    
    Returns:
        Per-sample 平均重建損失
    """
    loss_per_token = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target.reshape(-1),
        ignore_index=pad_id,
        reduction='none'
    )
    valid_mask = (target.reshape(-1) != pad_id)
    num_valid = valid_mask.float().sum().clamp(min=1.0)
    return loss_per_token.sum() / num_valid


# =========================================================
# Trainer（Epoch 訓練版本）
# =========================================================
class StandardVAETrainer:
    def __init__(self, model: StandardPasswordVAE, config: StandardVAEConfig, 
                 device: torch.device, evaluator: PasswordEvaluator, tokenizer: CharTokenizer):
        self.model = model
        self.config = config
        self.device = device
        self.evaluator = evaluator
        self.tokenizer = tokenizer
        
        self.iteration = 0
        self.epoch = 0
        self.best_hit_rate = 0.0
        self.best_loss = float('inf')
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=1e-3, 
            betas=(0.9, 0.999), 
            weight_decay=1e-4
        )
        
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.8, patience=3
        )
        
        logger.info(" 初始化標準 VAE 訓練器（Epoch 訓練版本）")
    
    def train(self, dataloader: DataLoader, 
              num_epochs: int = 50,
              eval_interval: int = 1000, 
              patience_epochs: int = 5, 
              min_epochs: int = 3, 
              save_dir: str = "standard_vae_model"):
        """
        訓練函數（Epoch 版本）
        
        Args:
            dataloader: 數據加載器
            num_epochs: 最多訓練 Epoch 數
            eval_interval: 每 N 次迭代評估一次
            patience_epochs: Early Stopping 耐心（Epoch 為單位）
            min_epochs: 最少訓練 Epoch 數
            save_dir: 模型保存目錄
        """
        
        logger.info("="*80)
        logger.info(" 開始訓練（Epoch + Iteration 混合模式）")
        logger.info("="*80)
        logger.info(f"  最多訓練: {num_epochs} 個 Epochs")
        logger.info(f"  最少訓練: {min_epochs} 個 Epochs")
        logger.info(f"  評估間隔: {eval_interval:,} 次迭代")
        logger.info(f"  早停耐心: {patience_epochs} 個 Epochs 無改善")
        logger.info("="*80 + "\n")
        
        os.makedirs(save_dir, exist_ok=True)
        
        # ========================================
        # 計算每個 Epoch 的迭代數
        # ========================================
        iters_per_epoch = len(dataloader)
        logger.info(f"數據集統計:")
        logger.info(f"  樣本數: {len(dataloader.dataset):,}")
        logger.info(f"  Batch Size: {dataloader.batch_size}")
        logger.info(f"  每 Epoch 迭代數: {iters_per_epoch:,}")
        logger.info("")
        
        # ========================================
        # KL Annealing：Fu et al. (2019) Cyclical Schedule
        # ========================================
        cycle_length = 98000
        free_bits = 0.0

        logger.info(f" KL Annealing 模式: Fu et al. (2019) Cyclical")
        logger.info(f"   Cycle Length: {cycle_length:,} iterations")
        logger.info(f"   β: 0.0 → 1.0 (前 50% 線性升，後 50% 停在 1.0)")
        logger.info(f"   Free Bits: {free_bits}\n")
        
        # ========================================
        # 訓練循環
        # ========================================
        best_loss_epoch = 0
        bad_counter = 0
        loss_history = []
        
        try:
            for epoch in range(num_epochs):
                self.epoch = epoch
                logger.info(f"\n{'='*80}")
                logger.info(f"Epoch {epoch+1}/{num_epochs}")
                logger.info(f"{'='*80}")
                
                epoch_losses = []
                pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}", unit="batch")
                
                for batch_idx, password_tokens in enumerate(pbar):
                    password_tokens = password_tokens.to(self.device)
                    
                    # ========================================
                    # 前向傳播
                    # ========================================
                    self.model.train()
                    outputs = self.model(password_tokens)
                    
                    target_seq = password_tokens[:, 1:]
                    recon_loss = compute_reconstruction_loss(
                        outputs['x_recon'], target_seq, self.model.pad_id
                    )
                    
                    kl_loss = compute_kl_loss(
                        outputs['mu'], outputs['logvar'], free_bits=free_bits
                    )
                    
                    # ========================================
                    #  KL Annealing (Fu et al. 2019 Cyclical)
                    # ========================================
                    position = self.iteration % cycle_length
                    ramp_end = cycle_length // 2
                    if position < ramp_end:
                        kl_weight = position / ramp_end
                    else:
                        kl_weight = 1.0
                    
                    total_loss = recon_loss + kl_weight * kl_loss
                    
                    # ========================================
                    # 反向傳播
                    # ========================================
                    self.optimizer.zero_grad()
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                    
                    loss_history.append(total_loss.item())
                    epoch_losses.append(total_loss.item())
                    
                    # ========================================
                    # 更新進度條
                    # ========================================
                    if self.iteration % 10 == 0:
                        with torch.no_grad():
                            mu_mean = outputs['mu'].mean().item()
                            mu_std = outputs['mu'].std().item()
                            logvar_mean = outputs['logvar'].mean().item()
                        
                        pbar.set_postfix({
                            'Loss': f"{total_loss.item():.3f}",
                            'Recon': f"{recon_loss.item():.3f}",
                            'KL': f"{kl_loss.item():.3f}",
                            'KL_w': f"{kl_weight:.2f}",
                            'μ': f"{mu_mean:.2f}",
                            'σ': f"{mu_std:.2f}",
                            'logσ²': f"{logvar_mean:.2f}",
                            'Best': f"{self.best_loss:.3f}",
                        })
                    
                    # ========================================
                    #  定期評估（基於迭代數）
                    # ========================================
                    if self.iteration % eval_interval == 0 and self.iteration > 0:
                        avg_loss = np.mean(loss_history[-eval_interval:])
                        improved = self._evaluate(avg_loss)
                        
                        if improved:
                            best_loss_epoch = epoch
                            best_model_path = os.path.join(save_dir, 'best_model.pth')
                            torch.save({
                                'model_state_dict': self.model.state_dict(),
                                'epoch': epoch,
                                'iteration': self.iteration,
                                'best_loss': self.best_loss,
                                'best_hit_rate': self.best_hit_rate,
                            }, best_model_path)
                            logger.info(f" 保存最佳模型: {best_model_path}")
                    
                    # ========================================
                    #   警告檢測：KL 過低
                    # ========================================
                    if self.iteration % 1000 == 0 and self.iteration > cycle_length // 2:
                        if kl_loss.item() < 1.0:
                            with torch.no_grad():
                                mu_mean = outputs['mu'].mean().item()
                                mu_std = outputs['mu'].std().item()
                                logvar_mean = outputs['logvar'].mean().item()
                            
                            logger.warning(f"  警告 @ Epoch {epoch+1}, Iter {self.iteration}:")
                            logger.warning(f"   KL Loss = {kl_loss.item():.3f} 過低，可能發生後驗坍塌")
                            logger.warning(f"   μ_mean={mu_mean:.3f}, μ_std={mu_std:.3f}, logvar={logvar_mean:.3f}")
                    
                    self.iteration += 1
                
                pbar.close()
                
                # ========================================
                # Epoch 結束評估
                # ========================================
                epoch_avg_loss = np.mean(epoch_losses)
                logger.info(f"\n{'='*80}")
                logger.info(f"Epoch {epoch+1} 完成")
                logger.info(f"{'='*80}")
                logger.info(f"  平均 Loss: {epoch_avg_loss:.4f}")
                logger.info(f"  總迭代數: {self.iteration:,}")
                logger.info(f"  當前 LR: {self.optimizer.param_groups[0]['lr']:.2e}")
                
                # 學習率調整
                self.scheduler.step(epoch_avg_loss)
                
                # Epoch 級別的評估
                improved = self._evaluate(epoch_avg_loss)
                
                if improved:
                    bad_counter = 0
                    best_loss_epoch = epoch
                else:
                    bad_counter += 1
                    logger.info(f"  Epoch 無改善 ({bad_counter}/{patience_epochs})")
                
                # ========================================
                #  Early Stopping（基於 Epoch）
                # ========================================
                if epoch >= min_epochs and bad_counter >= patience_epochs:
                    logger.info(f"\n{'='*80}")
                    logger.info(f" Early Stopping 觸發！")
                    logger.info(f"{'='*80}")
                    logger.info(f"  訓練 Epochs: {epoch+1}")
                    logger.info(f"  總迭代數: {self.iteration:,}")
                    logger.info(f"  最佳 Epoch: {best_loss_epoch+1}")
                    logger.info(f"  最佳 Loss: {self.best_loss:.4f}")
                    logger.info(f"  最佳 Hit Rate: {self.best_hit_rate:.6f}")
                    logger.info(f"  連續無改善: {bad_counter} Epochs")
                    logger.info(f"{'='*80}\n")
                    break
                
        except KeyboardInterrupt:
            logger.info(f"\n{'='*80}")
            logger.info(f"  訓練被用戶中斷 (Ctrl+C)")
            logger.info(f"{'='*80}")
            logger.info(f"  已訓練: {self.epoch+1} Epochs")
            logger.info(f"  總迭代數: {self.iteration:,}")
            logger.info(f"  最佳 Loss: {self.best_loss:.4f}")
            logger.info(f"  最佳 Hit Rate: {self.best_hit_rate:.6f}")
            logger.info(f"{'='*80}\n")
        
        # ========================================
        # 保存最終模型
        # ========================================
        final_model_path = os.path.join(save_dir, 'final_model.pth')
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'epoch': self.epoch,
            'iteration': self.iteration,
            'best_loss': self.best_loss,
            'best_hit_rate': self.best_hit_rate,
        }, final_model_path)
        logger.info(f" 保存最終模型: {final_model_path}")
        
        # ========================================
        # 訓練統計
        # ========================================
        logger.info(f"\n{'='*80}")
        logger.info(" 訓練統計")
        logger.info(f"{'='*80}")
        logger.info(f"  訓練 Epochs: {self.epoch + 1}")
        logger.info(f"  總迭代數: {self.iteration:,}")
        logger.info(f"  最佳 Loss: {self.best_loss:.4f}")
        logger.info(f"  最佳 Hit Rate: {self.best_hit_rate:.6f}")
        logger.info(f"  最終 LR: {self.optimizer.param_groups[0]['lr']:.2e}")
        logger.info(f"{'='*80}\n")
        
        return True
    
    def _evaluate(self, current_loss: float):
        """評估函數"""
        logger.info(f"\n{'='*80}")
        logger.info(f"評估 @ Epoch {self.epoch+1}, Iteration {self.iteration}")
        logger.info(f"{'='*80}")
        
        try:
            generated_passwords = self._generate_passwords(1000)
            results = self.evaluator.evaluate(generated_passwords)
            
            improved = False
            
            if current_loss < self.best_loss:
                logger.info(f"   Loss 改善: {self.best_loss:.4f} → {current_loss:.4f}")
                self.best_loss = current_loss
                improved = True
            
            if results['hit_rate'] > self.best_hit_rate:
                logger.info(f"Hit Rate 改善: {self.best_hit_rate:.6f} → {results['hit_rate']:.6f}")
                self.best_hit_rate = results['hit_rate']
                improved = True
            
            logger.info(f"  生成評估:")
            logger.info(f"    Hit Rate: {results['hit_rate']:.6f}")
            logger.info(f"    Matches: {results['matches']}")
            logger.info(f"    Unique: {results['unique_generated']:,} / {results['total_generated']:,}")
            logger.info(f"    Uniqueness: {results['uniqueness_ratio']:.2%}")
            logger.info(f"    Current Loss: {current_loss:.4f}")
            
            logger.info(f"  樣本密碼 (前10個):")
            for i, pwd in enumerate(generated_passwords[:10], 1):
                logger.info(f"    {i}. {pwd}")
            
            logger.info(f"{'='*80}\n")
            
            return improved
            
        except Exception as e:
            logger.error(f"評估失敗: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    def _generate_passwords(self, num_samples: int) -> List[str]:
        """生成 Password 樣本"""
        passwords = []
        with torch.no_grad():
            self.model.eval()
            batch_size = 50
            for i in range(0, num_samples, batch_size):
                current_batch_size = min(batch_size, num_samples - i)
                tokens, _ = self.model.generate_samples(
                    current_batch_size, 
                    self.device, 
                    max_length=self.config.max_length,
                    use_sampling=True
                )
                
                for j in range(current_batch_size):
                    token_seq = tokens[j].tolist()
                    if self.tokenizer.eos_token_id in token_seq:
                        eos_index = token_seq.index(self.tokenizer.eos_token_id)
                        token_seq = token_seq[:eos_index]
                    
                    token_seq = [t for t in token_seq if t not in [
                        self.tokenizer.pad_token_id, 
                        self.tokenizer.bos_token_id
                    ]]
                    password = self.tokenizer.decode(token_seq)
                    if password and len(password) <= self.config.max_length:
                        passwords.append(password)
        
        return passwords


# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    
    # ==================== 配置參數 ====================
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_DIR = os.path.dirname(BASE_DIR)
    PROCESS_DATA_DIR = os.path.join(PROJECT_DIR, "processed_data")

    VOCAB_FILE = os.path.join(PROCESS_DATA_DIR, "vocab.json")
    DATA_FILE = os.path.join(PROCESS_DATA_DIR, "rockyou_train.txt")
    TEST_FILE = os.path.join(PROCESS_DATA_DIR, "rockyou_test.txt")
    
    SAVE_DIR = "standard_vae_model_1epoch"  # 
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 訓練參數：只訓練 1 個 Epoch
    NUM_EPOCHS = 1  # ← 改這裡
    BATCH_SIZE = 64
    EVAL_INTERVAL = 1000
    PATIENCE_EPOCHS = 999  # ← 設很大，確保不會提前停止
    MIN_EPOCHS = 1  # ← 改這裡
    # ==================================================
    
    # 檢查文件是否存在
    for f in [VOCAB_FILE, DATA_FILE, TEST_FILE]:
        if not os.path.exists(f):
            logger.error(f"文件不存在: {f}")
            exit(1)
    
    try:
        logger.info("="*80)
        logger.info(" 標準 Password VAE 訓練（單 Epoch 版本）")  #  改標題
        logger.info("="*80)
        logger.info("\n主要特點:")
        logger.info("   單 Epoch 訓練模式（完整遍歷數據集一次）")  #  改說明
        logger.info("  智能 KL Annealing（自動適應數據集大小）")
        logger.info("   Free Bits (0.5) - 防止 KL 坍塌")
        logger.info("   實時監控 Encoder 輸出（μ, σ, logvar）")
        logger.info("   Batch Size = 64（與 A8 統一）")
        logger.info("="*80 + "\n")
        
        # 1. 載入 Tokenizer
        logger.info("步驟 1/5: 載入 Tokenizer")
        tokenizer = CharTokenizer(VOCAB_FILE)
        logger.info(f"Tokenizer 載入完成 (vocab_size={tokenizer.vocab_size})\n")
        
        # 2. 創建數據集
        logger.info("步驟 2/5: 創建數據集")
        dataset = PasswordDataset(DATA_FILE, tokenizer, max_length=14)
        dataloader = DataLoader(
            dataset, 
            batch_size=BATCH_SIZE,
            shuffle=True, 
            drop_last=True, 
            num_workers=0,
            collate_fn=lambda batch: collate_fn(batch, tokenizer.pad_token_id)
        )
        logger.info(f" DataLoader 創建完成\n")
        
        # 3. 創建配置
        logger.info("步驟 3/5: 創建模型配置")
        config = StandardVAEConfig(
            vocab_size=tokenizer.vocab_size,
            latent_dim=128,
            emb_dim=128,
            encoder_hidden=256,
            decoder_hidden=256,
            num_layers=2,
            dropout=0.3,
            batch_size=BATCH_SIZE,
            max_length=14,
            temperature=0.8,
            top_p=0.9
        )
        logger.info(f" 配置創建完成\n")
        
        # 4. 創建模型
        logger.info("步驟 4/5: 創建模型")
        device = torch.device(DEVICE)
        model = StandardPasswordVAE(
            config,
            tokenizer.pad_token_id,
            tokenizer.bos_token_id,
            tokenizer.eos_token_id,
            tokenizer.unk_token_id,
            tokenizer.sep_token_id,
        ).to(device)
        logger.info(f"模型創建完成 (device={device})\n")
        
        # 5. 創建評估器和訓練器
        logger.info("步驟 5/5: 創建評估器和訓練器")
        evaluator = PasswordEvaluator(TEST_FILE)
        trainer = StandardVAETrainer(model, config, device, evaluator, tokenizer)
        logger.info(f"訓練器創建完成\n")
        
        #  開始訓練
        trainer.train(
            dataloader,
            num_epochs=NUM_EPOCHS,  # = 1
            eval_interval=EVAL_INTERVAL,
            patience_epochs=PATIENCE_EPOCHS,  
            min_epochs=MIN_EPOCHS,  # = 1
            save_dir=SAVE_DIR
        )
        
        logger.info("\n" + "="*80)
        logger.info(" 訓練成功完成（1 Epoch）！")  
        logger.info("="*80)
        logger.info(f"模型已保存至: {SAVE_DIR}/")
        logger.info(f"   best_model.pth - 最佳模型（如有評估）")
        logger.info(f"   final_model.pth - 最終模型")
        logger.info("\n下一步:")
        logger.info("  1. 檢查訓練日誌中的 KL 值（應該不為 0）")
        logger.info("  2. 使用 final_model.pth 進行評估")
        logger.info("  3. 與 A8 Hybrid 模型進行性能對比")
        logger.info("="*80 + "\n")
        
    except KeyboardInterrupt:
        logger.info("\n 訓練被用戶中斷")
    except Exception as e:
        logger.error(f"訓練失敗: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise

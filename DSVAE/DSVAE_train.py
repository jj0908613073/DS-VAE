import os
import json
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import warnings
from typing import Tuple, Optional, Dict, Any, List
import logging
from dataclasses import dataclass
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import re
from collections import Counter
import math
import gc

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)


# =========================================================
# PasswordPatternExtractor
# =========================================================
class PasswordPatternExtractor:
    def __init__(self, min_freq: int = 5, coverage: float = 0.995):
        self.char_types = {
            'L': r'[a-z]',
            'U': r'[A-Z]',
            'D': r'[0-9]',
            'S': r'[!@#$%^&*()_+\-=\[\]{};\':"\\|,.<>/?`~]'
        }
        self.min_freq = min_freq
        self.coverage = coverage
        self.pattern_vocab = {"<PAD>": 0, "<UNK>": 1}
        self.id_to_pattern = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_size = 2
        self.data = []

    def extract_pattern(self, password: str) -> str:
        pattern = ""
        for char in password:
            if re.match(self.char_types['L'], char):
                pattern += 'L'
            elif re.match(self.char_types['U'], char):
                pattern += 'U'
            elif re.match(self.char_types['D'], char):
                pattern += 'D'
            elif re.match(self.char_types['S'], char):
                pattern += 'S'
            else:
                pattern += '?'
        return pattern

    def build_vocab(self, passwords: List[str], save_path: str = None):
        pattern_counts = Counter(self.extract_pattern(pwd) for pwd in passwords)
        total = sum(pattern_counts.values())

        self.pattern_vocab = {"<PAD>": 0, "<UNK>": 1}
        coverage_count, keep_count = 0, 0

        for pattern, count in pattern_counts.most_common():
            if count < self.min_freq:
                continue
            coverage_count += count
            keep_count += 1
            self.pattern_vocab[pattern] = len(self.pattern_vocab)
            if coverage_count / total >= self.coverage:
                break

        self.id_to_pattern = {v: k for k, v in self.pattern_vocab.items()}
        self.vocab_size = len(self.pattern_vocab)

        if save_path:
            self.save_vocab(save_path)

        return {
            "total_patterns": len(pattern_counts),
            "kept_patterns": keep_count,
            "coverage": coverage_count / total,
            "vocab_size": self.vocab_size
        }

    def pattern_to_id(self, pattern: str) -> int:
        return self.pattern_vocab.get(pattern, self.pattern_vocab["<UNK>"])

    def id_to_pattern_str(self, pid: int) -> str:
        return self.id_to_pattern.get(pid, "<UNK>")

    def save_vocab(self, file_path: str):
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.pattern_vocab, f, ensure_ascii=False, indent=2)

    def load_vocab(self, file_path: str):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Pattern vocab 檔案不存在: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            self.pattern_vocab = json.load(f)
        self.id_to_pattern = {v: k for k, v in self.pattern_vocab.items()}
        self.vocab_size = len(self.pattern_vocab)


# =========================================================
# Config
# =========================================================
@dataclass
class SimplifiedDSSVAEConfig:
    vocab_size: int = 95
    pattern_vocab_size: int = 60
    latent_dim: int = 128
    pattern_dim: int = 64
    char_dim: int = 64

    emb_dim: int = 128
    encoder_hidden: int = 256
    decoder_hidden: int = 256
    num_layers: int = 2
    dropout: float = 0.3

    batch_size: int = 64
    max_length: int = 14
    lr: float = 1e-3

    lambda_kl_pattern: float = 1.0
    lambda_kl_char: float = 1.0
    lambda_pattern_multi: float = 3.0
    lambda_pattern_adv: float = 0.3
    lambda_char_adv: float = 0.3
    lambda_char_content: float = 0.3
    lambda_club: float = 0.1

    min_logvar: float = -10.0
    max_logvar: float = 4.0
    free_bits: float = 0.0

    temperature: float = 0.8
    top_p: float = 0.9

    grad_clip_norm: float = 1.0

    def __post_init__(self):
        assert self.pattern_dim + self.char_dim == self.latent_dim


# =========================================================
# Utilities
# =========================================================
def cosine_annealing_kl_beta(iteration: int, cycle_length: int = 98000,
                            beta_max: float = 1.0, beta_min: float = 0.0,
                            ratio: float = 0.5) -> float:
    """Fu et al. (2019) Cyclical Annealing Schedule：
    前 ratio 比例線性從 beta_min 升至 beta_max，後段停在 beta_max。
    預設 cycle_length=98000，ratio=0.5。
    """
    position = iteration % cycle_length
    ramp_end = int(cycle_length * ratio)
    if position < ramp_end:
        t = position / ramp_end
        beta = beta_min + (beta_max - beta_min) * t
    else:
        beta = beta_max
    return float(beta)


def weights_init(m):
    classname = m.__class__.__name__
    if 'Linear' in classname:
        nn.init.xavier_uniform_(m.weight.data, gain=0.5)
        if m.bias is not None:
            nn.init.zeros_(m.bias.data)
    elif 'GRU' in classname or 'LSTM' in classname:
        for name, param in m.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param, gain=0.5)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param, gain=0.5)
            elif 'bias' in name:
                nn.init.zeros_(param)
    elif 'Embedding' in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.05)


def force_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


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
# Dataset
# =========================================================
class PasswordDataset(Dataset):
    def __init__(self, file_path: str, tokenizer: CharTokenizer,
                 pattern_extractor: PasswordPatternExtractor,
                 max_length: int = None,
                 pattern_vocab_file: str = "pattern_vocab_a8_hybrid.json"):
        with open(file_path, encoding="utf-8", errors="ignore") as f:
            self.data = [line.rstrip("\n") for line in f if line.strip()]

        self.tokenizer = tokenizer
        self.pattern_extractor = pattern_extractor
        self.pattern_extractor.data = self.data

        if os.path.exists(pattern_vocab_file):
            self.pattern_extractor.load_vocab(pattern_vocab_file)
            logger.info(f"載入現有 Pattern vocab: {pattern_vocab_file} (大小={self.pattern_extractor.vocab_size})")
        else:
            stats = self.pattern_extractor.build_vocab(self.data, save_path=pattern_vocab_file)
            logger.info(f"建立新的 Pattern vocab 並保存至 {pattern_vocab_file}")
            logger.info(f"模式統計: {stats['total_patterns']} → 保留 {stats['kept_patterns']} 種 (覆蓋率 {stats['coverage']:.2%})")

        logger.info(f"加載了 {len(self.data)} 條密碼數據")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        pwd = self.data[idx]
        token_ids = torch.tensor(self.tokenizer.encode(pwd), dtype=torch.long)
        pattern = self.pattern_extractor.extract_pattern(pwd)
        pattern_id = torch.tensor(self.pattern_extractor.pattern_to_id(pattern), dtype=torch.long)
        return token_ids, pattern_id


def collate_fn(batch, pad_id):
    password_tokens, pattern_labels = zip(*batch)

    max_len = max(len(x) for x in password_tokens)
    padded_tokens = []
    for tokens in password_tokens:
        if len(tokens) < max_len:
            padded = torch.cat([tokens, torch.full((max_len - len(tokens),), pad_id, dtype=torch.long)])
        else:
            padded = tokens
        padded_tokens.append(padded)

    return torch.stack(padded_tokens), torch.stack(pattern_labels)


def make_collate_fn(pad_id):
    def _collate_fn(batch):
        return collate_fn(batch, pad_id)
    return _collate_fn


# =========================================================
# Adversarial Components
# =========================================================
class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * -ctx.alpha, None


class AdversarialClassifier(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, output_dim)
        )

        self.grad_scale = 0.1
        self.max_grad_scale = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = GradientReversalLayer.apply(x, self.grad_scale)
        return self.network(x)

    def set_grad_scale(self, scale: float):
        self.grad_scale = min(scale, self.max_grad_scale)


class CLUBEstimator(nn.Module):
    """CLUB: Contrastive Log-ratio Upper Bound (Cheng et al., NeurIPS 2020).
    學一個變分近似 q(z_char|z_pattern)，提供 MI(z_pattern, z_char) 的可微上界。
    """
    def __init__(self, x_dim: int, y_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.mu_net = nn.Sequential(
            nn.Linear(x_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, y_dim)
        )
        self.logvar_net = nn.Sequential(
            nn.Linear(x_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, y_dim)
        )

    def _get_mu_logvar(self, x: torch.Tensor):
        mu = self.mu_net(x)
        logvar = self.logvar_net(x).clamp(-10.0, 4.0)
        return mu, logvar

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """CLUB 上界：最小化此值 = 最小化 MI(x, y)。梯度流回 encoder。"""
        mu, logvar = self._get_mu_logvar(x)
        var = logvar.exp()
        log_prob_paired = -0.5 * ((y - mu).pow(2) / var + logvar).sum(dim=1)
        mu_exp     = mu.unsqueeze(1)
        logvar_exp = logvar.unsqueeze(1)
        y_exp      = y.unsqueeze(0)
        log_prob_cross = -0.5 * (
            (y_exp - mu_exp).pow(2) / logvar_exp.exp() + logvar_exp
        ).sum(dim=2)
        log_prob_shuffled = log_prob_cross.mean(dim=1)
        return (log_prob_paired - log_prob_shuffled).mean()

    def learning_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """NLL：訓練估計器本身，輸入須已 detach。"""
        mu, logvar = self._get_mu_logvar(x)
        return 0.5 * ((y - mu).pow(2) / logvar.exp() + logvar).sum(dim=1).mean()


# =========================================================
# Encoder
# =========================================================
class DSSVAEEncoder(nn.Module):
    def __init__(self, config: SimplifiedDSSVAEConfig, pad_id: int):
        super().__init__()
        self.config = config
        self.pad_id = pad_id

        self.embedding = nn.Embedding(config.vocab_size, config.emb_dim, padding_idx=pad_id)
        self.emb_dropout = nn.Dropout(config.dropout)

        self.gru = nn.GRU(
            config.emb_dim, config.encoder_hidden, num_layers=config.num_layers,
            batch_first=True, dropout=config.dropout if config.num_layers > 1 else 0,
            bidirectional=True
        )

        self.layer_norm = nn.LayerNorm(config.encoder_hidden * 2)

        self.attention = nn.Sequential(
            nn.Linear(config.encoder_hidden * 2, config.encoder_hidden),
            nn.Tanh(),
            nn.Dropout(config.dropout),
            nn.Linear(config.encoder_hidden, 1)
        )

        self.fc_pattern_mu = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.encoder_hidden * 2, config.pattern_dim)
        )
        self.fc_pattern_logvar = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.encoder_hidden * 2, config.pattern_dim)
        )

        self.fc_char_mu = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.encoder_hidden * 2, config.char_dim)
        )
        self.fc_char_logvar = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.encoder_hidden * 2, config.char_dim)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pad_mask = (x != self.pad_id)
        embedded = self.emb_dropout(self.embedding(x))

        gru_out, _ = self.gru(embedded)
        gru_out = self.layer_norm(gru_out)

        attn_scores = self.attention(gru_out).squeeze(-1)
        attn_scores = attn_scores.masked_fill(~pad_mask, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=1)
        context = torch.sum(gru_out * attn_weights.unsqueeze(-1), dim=1)

        mu_pattern = self.fc_pattern_mu(context)
        logvar_pattern = self.fc_pattern_logvar(context)
        logvar_pattern = torch.clamp(logvar_pattern, self.config.min_logvar, self.config.max_logvar)

        mu_char = self.fc_char_mu(context)
        logvar_char = self.fc_char_logvar(context)
        logvar_char = torch.clamp(logvar_char, self.config.min_logvar, self.config.max_logvar)

        return mu_pattern, logvar_pattern, mu_char, logvar_char


# =========================================================
# Hybrid Decoder
# =========================================================
class HybridDSSVAEDecoder(nn.Module):
    """混合解碼策略：
    - z_pattern 初始化 GRU 隱藏狀態，控制密碼整體結構
    - z_char 於每個解碼步驟注入 GRU 輸入，提供字符層次條件
    """

    def __init__(self, config: SimplifiedDSSVAEConfig, pad_id: int, bos_id: int, eos_id: int,
                 unk_id: int = 1, sep_id: int = 4):
        super().__init__()
        self.config = config
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.forbidden_ids = [pad_id, bos_id, unk_id, sep_id]

        self.embedding = nn.Embedding(config.vocab_size, config.emb_dim, padding_idx=pad_id)
        self.emb_dropout = nn.Dropout(config.dropout)

        self.gru = nn.GRU(
            config.emb_dim + config.char_dim,
            config.decoder_hidden,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0
        )

        self.pattern_to_hidden = nn.Sequential(
            nn.Linear(config.pattern_dim, config.decoder_hidden * 2),
            nn.BatchNorm1d(config.decoder_hidden * 2),
            nn.Tanh(),
            nn.Dropout(config.dropout),
            nn.Linear(config.decoder_hidden * 2, config.decoder_hidden * config.num_layers)
        )

        self.layer_norm = nn.LayerNorm(config.decoder_hidden)

        self.output_projection = nn.Sequential(
            nn.Linear(config.decoder_hidden, config.decoder_hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.decoder_hidden, config.vocab_size)
        )

    def init_hidden(self, z_pattern: torch.Tensor) -> torch.Tensor:
        batch_size = z_pattern.size(0)
        hidden_flat = self.pattern_to_hidden(z_pattern)
        hidden = hidden_flat.view(batch_size, self.config.num_layers, self.config.decoder_hidden)
        return hidden.transpose(0, 1).contiguous()

    def forward(self, z_pattern: torch.Tensor, z_char: torch.Tensor,
                input_sequence: Optional[torch.Tensor] = None,
                max_length: int = 14, use_sampling: bool = False):
        hidden = self.init_hidden(z_pattern)

        if input_sequence is not None:
            return self._teacher_forcing_forward(hidden, z_char, input_sequence)
        else:
            return self._autoregressive_forward(hidden, z_char, max_length, z_pattern.device, use_sampling)

    def _teacher_forcing_forward(self, hidden, z_char, input_sequence):
        batch_size, seq_len = input_sequence.shape
        embedded = self.emb_dropout(self.embedding(input_sequence))

        z_char_expanded = z_char.unsqueeze(1).expand(batch_size, seq_len, -1)
        gru_input = torch.cat([embedded, z_char_expanded], dim=-1)

        gru_out, _ = self.gru(gru_input, hidden)
        gru_out = self.layer_norm(gru_out)

        return self.output_projection(gru_out)

    def _autoregressive_forward(self, hidden, z_char, max_length: int, device, use_sampling: bool = False):
        batch_size = z_char.size(0)
        current_input = torch.full((batch_size, 1), self.bos_id, dtype=torch.long, device=device)
        logits_list, tokens_list = [], []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_length):
            embedded = self.embedding(current_input)

            z_char_step = z_char.unsqueeze(1)
            gru_input = torch.cat([embedded, z_char_step], dim=-1)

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
# A8 Hybrid Model
# =========================================================
class A8_Hybrid_PasswordDSSVAE(nn.Module):
    """單階段訓練的 DSS-VAE，使用混合解碼器分離結構與字符空間。"""

    def __init__(self, config: SimplifiedDSSVAEConfig, pad_id: int, bos_id: int, eos_id: int,
                 unk_id: int = 1, sep_id: int = 4):
        super().__init__()
        self.config = config
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id

        self.encoder = DSSVAEEncoder(config, pad_id)
        self.decoder = HybridDSSVAEDecoder(config, pad_id, bos_id, eos_id, unk_id, sep_id)

        self.pattern_classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.pattern_dim, config.decoder_hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.decoder_hidden, config.pattern_vocab_size)
        )

        self.pattern_adversary = AdversarialClassifier(
            config.char_dim, config.pattern_vocab_size, hidden_dim=256
        )

        self.club_estimator = CLUBEstimator(config.pattern_dim, config.char_dim, hidden_dim=128)

        self.char_adversary = AdversarialClassifier(
            config.pattern_dim, config.vocab_size, hidden_dim=256
        )

        self.char_content_classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.char_dim, config.decoder_hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.decoder_hidden, config.vocab_size)
        )

        self.pattern_embedding = nn.Embedding(config.pattern_vocab_size, config.pattern_dim)
        self.pattern_embedding_logvar = nn.Embedding(config.pattern_vocab_size, config.pattern_dim)

        self.apply(weights_init)
        nn.init.constant_(self.pattern_embedding_logvar.weight, -2.0)
        self._log_model_info()

    def _log_model_info(self):
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        decoder_params = sum(p.numel() for p in self.decoder.parameters())
        classifier_params = sum(p.numel() for p in self.pattern_classifier.parameters())
        adversary_params = sum(p.numel() for p in self.pattern_adversary.parameters()) + \
                          sum(p.numel() for p in self.char_adversary.parameters())
        char_content_params = sum(p.numel() for p in self.char_content_classifier.parameters())
        embedding_params = sum(p.numel() for p in self.pattern_embedding.parameters()) + \
                           sum(p.numel() for p in self.pattern_embedding_logvar.parameters())
        club_params = sum(p.numel() for p in self.club_estimator.parameters())
        total_params = encoder_params + decoder_params + classifier_params + adversary_params + char_content_params + embedding_params + club_params

        logger.info(f"A8 Hybrid 模型參數統計 (混合 Decoder):")
        logger.info(f"  Encoder: {encoder_params:,}")
        logger.info(f"  Decoder (Hybrid): {decoder_params:,}")
        logger.info(f"  Pattern Classifier: {classifier_params:,}")
        logger.info(f"  Adversarial Classifiers: {adversary_params:,}")
        logger.info(f"  Char Content Classifier: {char_content_params:,}")
        logger.info(f"  Pattern Embedding: {embedding_params:,}")
        logger.info(f"  CLUB Estimator: {club_params:,}")
        logger.info(f"  Total: {total_params:,}")
        logger.info(f"  z_pattern → Hidden Init (結構控制)")
        logger.info(f"  z_char → Step-wise Injection (字符條件)")

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def sample_pattern_latent(self, pattern_ids: torch.Tensor) -> torch.Tensor:
        mu = self.pattern_embedding(pattern_ids)
        logvar = self.pattern_embedding_logvar(pattern_ids)
        logvar = torch.clamp(logvar, self.config.min_logvar, self.config.max_logvar)
        return self.reparameterize(mu, logvar)

    def compute_char_distribution(self, password_tokens: torch.Tensor) -> torch.Tensor:
        batch_size = password_tokens.size(0)
        mask = (
            (password_tokens != self.pad_id) &
            (password_tokens != self.bos_id) &
            (password_tokens != self.eos_id)
        )
        char_dist = torch.zeros(batch_size, self.config.vocab_size, device=password_tokens.device)
        indices = password_tokens.clamp(0, self.config.vocab_size - 1)
        char_dist.scatter_add_(1, indices, mask.float())
        totals = char_dist.sum(dim=1, keepdim=True)
        uniform = torch.ones(batch_size, self.config.vocab_size, device=password_tokens.device) / self.config.vocab_size
        char_dist = torch.where(totals > 0, char_dist / totals, uniform)
        return char_dist

    def forward(self, x: torch.Tensor, pattern_labels: Optional[torch.Tensor] = None):
        mu_pattern, logvar_pattern, mu_char, logvar_char = self.encoder(x)

        z_pattern = self.reparameterize(mu_pattern, logvar_pattern)
        z_char = self.reparameterize(mu_char, logvar_char)

        input_ids = x[:, :-1]
        x_recon = self.decoder(z_pattern, z_char, input_ids)

        pattern_logits = self.pattern_classifier(z_pattern)
        pattern_adv_logits = self.pattern_adversary(z_char)

        char_dist_target = self.compute_char_distribution(x)

        char_adv_logits = self.char_adversary(z_pattern)
        char_content_logits = self.char_content_classifier(z_char)

        return {
            'mu_pattern': mu_pattern,
            'logvar_pattern': logvar_pattern,
            'mu_char': mu_char,
            'logvar_char': logvar_char,
            'z_pattern': z_pattern,
            'z_char': z_char,
            'x_recon': x_recon,
            'pattern_logits': pattern_logits,
            'pattern_adv_logits': pattern_adv_logits,
            'char_adv_logits': char_adv_logits,
            'char_content_logits': char_content_logits,
            'char_dist_target': char_dist_target
        }

    def generate_samples(self, batch_size: int, device, max_length: int = 14):
        z_pattern = torch.randn(batch_size, self.config.pattern_dim, device=device)
        z_char = torch.randn(batch_size, self.config.char_dim, device=device)
        _, tokens = self.decoder(z_pattern, z_char, max_length=max_length, use_sampling=True)
        return tokens, z_pattern, z_char

    def transfer_pattern(self, x: torch.Tensor, target_pattern_id: int, device):
        with torch.no_grad():
            self.eval()
            mu_pattern, logvar_pattern, mu_char, logvar_char = self.encoder(x)
            z_char = self.reparameterize(mu_char, logvar_char)

            target_pattern = torch.tensor([target_pattern_id] * x.size(0), device=device)
            z_pattern_new = self.sample_pattern_latent(target_pattern)

            _, tokens = self.decoder(z_pattern_new, z_char, max_length=14, use_sampling=True)
            return tokens

    def transfer_char(self, x: torch.Tensor, device):
        with torch.no_grad():
            self.eval()
            mu_pattern, logvar_pattern, mu_char, logvar_char = self.encoder(x)
            z_pattern = self.reparameterize(mu_pattern, logvar_pattern)

            z_char_new = torch.randn(x.size(0), self.config.char_dim, device=device)

            _, tokens = self.decoder(z_pattern, z_char_new, max_length=14, use_sampling=True)
            return tokens


# =========================================================
# Loss Functions
# =========================================================
def compute_kl_loss(mu: torch.Tensor, logvar: torch.Tensor, free_bits: float = 0.0) -> torch.Tensor:
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    if free_bits > 0:
        kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
    kl_per_dim = torch.clamp(kl_per_dim, min=0.0, max=20.0)
    return kl_per_dim.sum(dim=1).mean()


def compute_pattern_multi_task_loss(pattern_logits: torch.Tensor, pattern_labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(pattern_logits, pattern_labels, label_smoothing=0.1)


def compute_adversarial_char_loss(char_adv_logits: torch.Tensor, char_dist_target: torch.Tensor) -> torch.Tensor:
    char_adv_log_probs = F.log_softmax(char_adv_logits, dim=-1)
    return F.kl_div(
        char_adv_log_probs,
        char_dist_target,
        reduction="batchmean"
    )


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
                'hit_rate': 0.0,
                'matched_passwords': []
            }

        generated_set = set(generated_passwords)
        matches = generated_set.intersection(self.test_passwords)

        unique_generated = len(generated_set)
        total_generated = len(generated_passwords)
        num_matches = len(matches)

        return {
            'total_generated': total_generated,
            'unique_generated': unique_generated,
            'uniqueness_ratio': unique_generated / max(total_generated, 1),
            'matches': num_matches,
            'hit_rate': num_matches / max(unique_generated, 1),
            'matched_passwords': list(matches)
        }


class A8_Hybrid_Trainer:
    """A8 Hybrid 訓練器。

    KL beta 以餘弦退火排程（週期 98000 iter，每 Epoch 約 4 個週期）。
    第一個 Epoch 結束前不觸發 Early Stop，確保模型有足夠預熱。
    """

    def __init__(self, model: A8_Hybrid_PasswordDSSVAE, config: SimplifiedDSSVAEConfig,
                 device: torch.device, evaluator: PasswordEvaluator,
                 pattern_extractor: PasswordPatternExtractor, dataloader: DataLoader,
                 log_dir="runs/A8_hybrid_decoder"):
        self.model = model
        self.config = config
        self.device = device
        self.evaluator = evaluator
        self.pattern_extractor = pattern_extractor
        self.dataloader = dataloader

        self.iteration = 0
        self.epoch = 0
        self.batches_per_epoch = len(dataloader)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = f"{log_dir}_{timestamp}"
        self.writer = SummaryWriter(log_dir=self.log_dir)

        self.main_params = [p for n, p in self.model.named_parameters()
                            if 'club_estimator' not in n]
        self.optimizer = torch.optim.AdamW(
            self.main_params,
            lr=config.lr,
            betas=(0.9, 0.999),
            weight_decay=1e-4,
            eps=1e-8
        )
        self.club_optimizer = torch.optim.Adam(
            self.model.club_estimator.parameters(), lr=1e-4
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.8, patience=3
        )

        self.eval_results = []
        self.best_hit_rate = 0.0
        self.best_loss = float('inf')
        self.loss_history = []

        logger.info("="*80)
        logger.info("A8 Hybrid 訓練器初始化 (改進版)")
        logger.info("="*80)
        logger.info(" 加入 Epoch 追蹤")
        logger.info(" 第一個 Epoch 免疫 Early Stop")
        logger.info(" 退火週期: 98000 iter (每 Epoch 4 個週期)")
        logger.info(f" 每個 Epoch: {self.batches_per_epoch:,} batches")
        logger.info(" 使用混合 Decoder:")
        logger.info("     - z_pattern → Hidden Init (結構控制)")
        logger.info("     - z_char → Step-wise Injection (多樣性)")
        logger.info("="*80 + "\n")

    def close_writer(self):
        if hasattr(self, 'writer'):
            self.writer.close()

    def _check_nan_losses(self, losses: Dict[str, torch.Tensor]) -> bool:
        for name, loss in losses.items():
            if isinstance(loss, torch.Tensor):
                if torch.isnan(loss).any() or torch.isinf(loss).any():
                    logger.warning(f"檢測到異常損失 {name}")
                    return True
            elif isinstance(loss, float):
                if math.isnan(loss) or math.isinf(loss):
                    logger.warning(f"檢測到異常損失 {name}")
                    return True
        return False

    def _compute_losses(self, outputs: Dict, password_tokens: torch.Tensor,
                       pattern_labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        target_seq = password_tokens[:, 1:]
        target_mask = (target_seq != self.model.pad_id)

        recon_loss_all = F.cross_entropy(
            outputs['x_recon'].reshape(-1, outputs['x_recon'].size(-1)),
            target_seq.reshape(-1),
            reduction="none",
            ignore_index=self.model.pad_id
        ).reshape(password_tokens.size(0), -1)
        num_valid = target_mask.float().sum().clamp(min=1.0)
        recon_loss = (recon_loss_all * target_mask.float()).sum() / num_valid

        kl_beta = cosine_annealing_kl_beta(self.iteration, 98000, 1.0, 0.0)
        kl_pattern_loss = compute_kl_loss(outputs['mu_pattern'], outputs['logvar_pattern'], self.config.free_bits)
        kl_char_loss = compute_kl_loss(outputs['mu_char'], outputs['logvar_char'], self.config.free_bits)

        pattern_multi_loss = compute_pattern_multi_task_loss(outputs['pattern_logits'], pattern_labels)
        pattern_adv_loss = compute_pattern_multi_task_loss(outputs['pattern_adv_logits'], pattern_labels)
        char_adv_loss = compute_adversarial_char_loss(outputs['char_adv_logits'], outputs['char_dist_target'])
        char_content_loss = compute_adversarial_char_loss(outputs['char_content_logits'], outputs['char_dist_target'])

        z_p, z_c = outputs['z_pattern'], outputs['z_char']
        # club_mi_loss 不在此計算：freeze estimator 後才在 train loop 重算，
        # 此處算出的圖是死圖且多佔記憶體，先放 placeholder
        club_estimator_loss = self.model.club_estimator.learning_loss(z_p.detach(), z_c.detach())

        return {
            'recon_loss': recon_loss,
            'kl_pattern_loss': kl_pattern_loss,
            'kl_char_loss': kl_char_loss,
            'pattern_multi_loss': pattern_multi_loss,
            'pattern_adv_loss': pattern_adv_loss,
            'char_adv_loss': char_adv_loss,
            'char_content_loss': char_content_loss,
            'club_mi_loss': torch.tensor(0.0, device=password_tokens.device),
            'club_estimator_loss': club_estimator_loss,
            'kl_beta': kl_beta
        }

    def train(self, dataloader: DataLoader, tokenizer: CharTokenizer,
              eval_interval: int = 10000, patience: int = 20,
              save_dir: str = None) -> bool:
        logger.info("="*80)
        logger.info("開始 A8 Hybrid 訓練 (改進版)")
        logger.info("="*80)
        logger.info(f"  評估間隔: {eval_interval:,} 次迭代")
        logger.info(f"  Early stopping 耐心: {patience} 次評估無改善")
        logger.info("="*80 + "\n")

        self.tokenizer = tokenizer

        pbar = tqdm(desc="A8 Hybrid Training", unit="iter")
        bad_counter = 0
        consecutive_nan_count = 0

        try:
            data_iter = iter(dataloader)

            while True:
                try:
                    password_tokens, pattern_labels = next(data_iter)
                except StopIteration:
                    # epoch boundary — reset iterator and update epoch counter
                    self.epoch += 1
                    logger.info(f"\n{'='*60}")
                    logger.info(f" Epoch {self.epoch} 完成 | Iter: {self.iteration:,}")
                    logger.info(f"{'='*60}\n")

                    self.writer.add_scalar('Epoch/Completed', self.epoch, self.iteration)

                    data_iter = iter(dataloader)
                    password_tokens, pattern_labels = next(data_iter)

                password_tokens = password_tokens.to(self.device)
                pattern_labels = pattern_labels.to(self.device)

                self.model.train()

                stage_progress = min(1.0, self.iteration / 98000)
                grad_scale = 0.1 + 0.9 * stage_progress
                self.model.pattern_adversary.set_grad_scale(grad_scale)
                self.model.char_adversary.set_grad_scale(grad_scale)

                outputs = self.model(password_tokens, pattern_labels)
                losses = self._compute_losses(outputs, password_tokens, pattern_labels)

                if self._check_nan_losses(losses):
                    consecutive_nan_count += 1
                    logger.warning(f"檢測到NaN損失 ({consecutive_nan_count}/3)")
                    if consecutive_nan_count >= 3:
                        logger.error("連續NaN，停止訓練")
                        break
                    continue
                else:
                    consecutive_nan_count = 0

                # Step 1: 獨立更新 CLUB estimator（只訓練 q(z_c|z_p)）
                self.club_optimizer.zero_grad()
                losses['club_estimator_loss'].backward()
                self.club_optimizer.step()

                # Step 2: 先凍結 estimator，再做 forward
                # 凍結後 forward 建的計算圖不含 estimator 參數作為 leaf，
                # backward 時梯度天然只流向 z_p/z_c → encoder，無需擔心雙重更新
                for p in self.model.club_estimator.parameters():
                    p.requires_grad_(False)

                z_p, z_c = outputs['z_pattern'], outputs['z_char']
                club_mi_loss_raw = self.model.club_estimator(z_p, z_c)
                club_mi_loss_fresh = club_mi_loss_raw.clamp(min=0.0)

                # Step 3: 主模型更新（clip 只算 main_params，estimator 由 club_optimizer 管）
                total_loss = (
                    losses['recon_loss'] +
                    losses['kl_beta'] * (
                        self.config.lambda_kl_pattern * losses['kl_pattern_loss'] +
                        self.config.lambda_kl_char * losses['kl_char_loss']
                    ) +
                    self.config.lambda_pattern_multi * losses['pattern_multi_loss'] +
                    self.config.lambda_pattern_adv * losses['pattern_adv_loss'] +
                    self.config.lambda_char_adv * losses['char_adv_loss'] +
                    self.config.lambda_char_content * losses['char_content_loss'] +
                    self.config.lambda_club * club_mi_loss_fresh
                )

                self.optimizer.zero_grad()
                total_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.main_params, max_norm=self.config.grad_clip_norm
                )

                self.optimizer.step()

                # Step 4: 解凍 estimator，供下一個 iteration 使用
                for p in self.model.club_estimator.parameters():
                    p.requires_grad_(True)

                losses['club_mi_loss'] = club_mi_loss_fresh

                self.loss_history.append(total_loss.item())

                if self.iteration % 100 == 0:
                    self._log_losses(losses, total_loss)

                if self.iteration % eval_interval == 0 and self.iteration > 0:
                    improved, avg_loss = self._evaluate(tokenizer)

                    self.scheduler.step(avg_loss)

                    # 第一個 Epoch 內只保存最佳模型，不累計 early stop 計數
                    if self.epoch >= 1:
                        if improved:
                            bad_counter = 0
                            if save_dir:
                                self._save_best_model(save_dir)
                        else:
                            bad_counter += 1
                            beta_now = losses['kl_beta']
                            logger.info(f" 無改善 ({bad_counter}/{patience})，β={beta_now:.3f}")

                            if bad_counter >= patience:
                                logger.info(f"\n" + "="*80)
                                logger.info(f" Early Stopping 觸發！")
                                logger.info(f"="*80)
                                logger.info(f"  已訓練: {self.epoch} 個 Epoch, {self.iteration:,} 次迭代")
                                logger.info(f"  連續 {bad_counter} 次評估無改善")
                                logger.info(f"  最佳 Loss: {self.best_loss:.4f}")
                                logger.info(f"  最佳 Hit Rate: {self.best_hit_rate:.6f}")
                                logger.info("="*80 + "\n")
                                break
                    else:
                        if improved:
                            if save_dir:
                                self._save_best_model(save_dir)
                        logger.info("第一個 Epoch 內，不計算 Early Stop")

                self.iteration += 1

                recent_loss = sum(self.loss_history[-10:]) / min(10, len(self.loss_history))

                current_cycle = (self.iteration // 98000) + 1
                cycle_progress = (self.iteration % 98000) / 98000 * 100

                pbar.set_postfix({
                    'Epoch': self.epoch,
                    'Cycle': f"{current_cycle}({cycle_progress:.0f}%)",
                    'Loss': f"{recent_loss:.3f}",
                    'Hit': f"{self.best_hit_rate:.4f}",
                    'Bad': f"{bad_counter}/{patience}" if self.epoch >= 1 else "N/A",
                    'β': f"{losses['kl_beta']:.2f}",
                    'CLUB': f"{club_mi_loss_raw.item():.4f}"
                })

                pbar.update(1)

        except KeyboardInterrupt:
            logger.info(f"\n" + "="*80)
            logger.info(f" 訓練被用戶中斷 (Ctrl+C)")
            logger.info(f"="*80)
            logger.info(f"  已訓練: {self.epoch} 個 Epoch, {self.iteration:,} 次迭代")
            logger.info(f"  最佳 Loss: {self.best_loss:.4f}")
            logger.info(f"  最佳 Hit Rate: {self.best_hit_rate:.6f}")
            logger.info("="*80 + "\n")

        finally:
            pbar.close()

        logger.info(f"\nA8 Hybrid 訓練結束")
        logger.info(f"  總 Epoch: {self.epoch}")
        logger.info(f"  總迭代數: {self.iteration:,}")
        logger.info(f"  最佳 Loss: {self.best_loss:.4f}")
        logger.info(f"  最佳 Hit Rate: {self.best_hit_rate:.6f}")

        return True

    def _save_best_model(self, save_dir: str):
        best_model_path = os.path.join(save_dir, 'best_model.pth')
        torch.save({
            'epoch': self.epoch,
            'iteration': self.iteration,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'club_optimizer_state_dict': self.club_optimizer.state_dict(),
            'best_loss': self.best_loss,
            'best_hit_rate': self.best_hit_rate,
            'config': self.config
        }, best_model_path)
        logger.info(f"保存最佳模型: {best_model_path}")

    def _log_losses(self, losses: Dict, total_loss: torch.Tensor):
        self.writer.add_scalar('Loss/Total', total_loss.item(), self.iteration)
        self.writer.add_scalar('Loss/Reconstruction', losses['recon_loss'].item(), self.iteration)
        self.writer.add_scalar('Loss/KL_Pattern', losses['kl_pattern_loss'].item(), self.iteration)
        self.writer.add_scalar('Loss/KL_Char', losses['kl_char_loss'].item(), self.iteration)
        self.writer.add_scalar('Loss/Pattern_Multi', losses['pattern_multi_loss'].item(), self.iteration)
        self.writer.add_scalar('Loss/Pattern_Adv', losses['pattern_adv_loss'].item(), self.iteration)
        self.writer.add_scalar('Loss/Char_Adv', losses['char_adv_loss'].item(), self.iteration)
        self.writer.add_scalar('Loss/Char_Content', losses['char_content_loss'].item(), self.iteration)
        self.writer.add_scalar('Loss/CLUB_MI', losses['club_mi_loss'].item(), self.iteration)
        self.writer.add_scalar('Loss/CLUB_Estimator', losses['club_estimator_loss'].item(), self.iteration)
        self.writer.add_scalar('Training/KL_Beta', losses['kl_beta'], self.iteration)
        self.writer.add_scalar('Training/Epoch', self.epoch, self.iteration)

        if self.iteration % 500 == 0:
            logger.info(f"[Epoch={self.epoch} Iter={self.iteration}] A8 Hybrid | "
                       f"Total={total_loss.item():.4f} | "
                       f"Recon={losses['recon_loss'].item():.4f} | "
                       f"KL_P={losses['kl_pattern_loss'].item():.4f} | "
                       f"KL_C={losses['kl_char_loss'].item():.4f} | "
                       f"β={losses['kl_beta']:.3f}")

    def _evaluate(self, tokenizer: CharTokenizer):
        logger.info(f"\n{'='*80}")
        logger.info(f"評估 @ Epoch {self.epoch}, Iteration {self.iteration}")
        logger.info(f"{'='*80}")

        try:
            generated_passwords = self._free_generate_passwords(1000, self.device)
            generation_results = self.evaluator.evaluate(generated_passwords)

            improved = False

            avg_loss = sum(self.loss_history[-50:]) / min(50, len(self.loss_history))

            if avg_loss < self.best_loss:
                logger.info(f" Loss 改善: {self.best_loss:.4f} → {avg_loss:.4f}")
                self.best_loss = avg_loss
                improved = True

            if generation_results['hit_rate'] > self.best_hit_rate:
                logger.info(f" Hit Rate 改善: {self.best_hit_rate:.6f} → {generation_results['hit_rate']:.6f}")
                self.best_hit_rate = generation_results['hit_rate']
                improved = True

            self.eval_results.append({
                'epoch': self.epoch,
                'iteration': self.iteration,
                'generation_type': 'free_sampling',
                **generation_results,
            })

            self.writer.add_scalar('Evaluation/Hit_Rate', generation_results['hit_rate'], self.iteration)
            self.writer.add_scalar('Evaluation/Unique_Passwords', generation_results['unique_generated'], self.iteration)
            self.writer.add_scalar('Evaluation/Matches', generation_results['matches'], self.iteration)
            self.writer.add_scalar('Evaluation/Avg_Loss', avg_loss, self.iteration)

            logger.info(f"  生成評估:")
            logger.info(f"    Hit Rate: {generation_results['hit_rate']:.6f}")
            logger.info(f"    Matches: {generation_results['matches']}")
            logger.info(f"    Unique: {generation_results['unique_generated']:,} / {generation_results['total_generated']:,}")
            logger.info(f"    Uniqueness: {generation_results['uniqueness_ratio']:.2%}")
            logger.info(f"    Current Loss: {avg_loss:.4f}")

            logger.info(f"{'='*80}\n")

            return improved, avg_loss

        except Exception as e:
            logger.error(f"評估失敗: {e}")
            return False, float('inf')

    def _free_generate_passwords(self, num_samples: int, device: torch.device) -> List[str]:
        passwords = []
        with torch.no_grad():
            self.model.eval()
            batch_size = min(50, num_samples)
            for i in range(0, num_samples, batch_size):
                current_batch_size = min(batch_size, num_samples - i)
                tokens, _, _ = self.model.generate_samples(current_batch_size, device, max_length=self.config.max_length)

                for j in range(current_batch_size):
                    token_seq = tokens[j].tolist()
                    if self.tokenizer.eos_token_id in token_seq:
                        eos_index = token_seq.index(self.tokenizer.eos_token_id)
                        token_seq = token_seq[:eos_index]

                    token_seq = [t for t in token_seq if t not in [self.tokenizer.pad_token_id, self.tokenizer.bos_token_id]]
                    password = self.tokenizer.decode(token_seq)
                    if password and len(password) <= self.config.max_length:
                        passwords.append(password)

        return passwords


# =========================================================
# Main Function
# =========================================================
def train_A8_hybrid(data_path: str, vocab_file: str, test_file: str, save_dir: str,
                    config: SimplifiedDSSVAEConfig, device: str = 'cuda'):
    """建立資料集、模型與訓練器，執行完整訓練流程並儲存最終權重。"""
    tokenizer = CharTokenizer(vocab_file)
    pattern_extractor = PasswordPatternExtractor()

    os.makedirs(save_dir, exist_ok=True)
    pattern_vocab_path = os.path.join(save_dir, "pattern_vocab_a8_hybrid.json")
    dataset = PasswordDataset(data_path, tokenizer, pattern_extractor, config.max_length,
                              pattern_vocab_file=pattern_vocab_path)
    config.vocab_size = tokenizer.vocab_size
    config.pattern_vocab_size = pattern_extractor.vocab_size

    dataloader = DataLoader(
        dataset, batch_size=config.batch_size, shuffle=True,
        drop_last=True, num_workers=0,
        collate_fn=make_collate_fn(tokenizer.pad_token_id)
    )

    batches_per_epoch = len(dataloader)
    logger.info(f"數據統計:")
    logger.info(f"  訓練樣本數: {len(dataset):,}")
    logger.info(f"  Batch Size: {config.batch_size}")
    logger.info(f"  每個 Epoch: {batches_per_epoch:,} batches")
    logger.info(f"  退火週期: 98000 iter → 每 Epoch 約 {batches_per_epoch / 98000:.1f} 個週期")

    device = torch.device(device)
    model = A8_Hybrid_PasswordDSSVAE(
        config, tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id,
        tokenizer.unk_token_id, tokenizer.sep_token_id
    ).to(device)

    evaluator = PasswordEvaluator(test_file)
    trainer = A8_Hybrid_Trainer(model, config, device, evaluator, pattern_extractor, dataloader)

    try:
        trainer.train(
            dataloader, tokenizer,
            eval_interval=10000,    # 每 1 萬 iter 評估一次
            patience=20,            #
            save_dir=save_dir
        )

        final_model_path = os.path.join(save_dir, 'A8_hybrid_multipattern1.pth')
        torch.save({
            'epoch': trainer.epoch,
            'iteration': trainer.iteration,
            'model_state_dict': model.state_dict(),
            'config': config
        }, final_model_path)
        logger.info(f" A8 Hybrid 最終模型已保存: {final_model_path}")

        if trainer.eval_results:
            final_result = trainer.eval_results[-1]
            logger.info(f"\n最終 A8 Hybrid 結果:")
            logger.info(f"  訓練 Epoch: {trainer.epoch}")
            logger.info(f"  訓練迭代數: {trainer.iteration:,}")
            logger.info(f"  最佳 Loss: {trainer.best_loss:.4f}")
            logger.info(f"  最佳 Hit Rate: {trainer.best_hit_rate:.6f}")
            logger.info(f"  最終匹配數: {final_result['matches']:,}")
            logger.info(f"  最終唯一生成數: {final_result['unique_generated']:,}")

        logger.info("\n 訓練完成!")
        return model, trainer.eval_results

    except Exception as e:
        logger.error(f"訓練失敗: {e}")
        raise
    finally:
        trainer.close_writer()
        force_cleanup()


def main():
    """主程序入口，設定路徑與超參數後啟動訓練。"""
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_DIR = os.path.dirname(BASE_DIR)
    PROCESS_DATA_DIR = os.path.join(PROJECT_DIR, "processed_data")

    VOCAB_FILE = os.path.join(PROCESS_DATA_DIR, "vocab.json")
    DATA_FILE = os.path.join(PROCESS_DATA_DIR, "rockyou_train.txt")
    TEST_FILE = os.path.join(PROCESS_DATA_DIR, "rockyou_test.txt")
    SAVE_DIR = os.path.join(PROJECT_DIR, "A8_hybrid_decoder_v2")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    config = SimplifiedDSSVAEConfig(
        latent_dim=128,
        pattern_dim=64,
        char_dim=64,
        emb_dim=128,
        encoder_hidden=256,
        decoder_hidden=256,
        num_layers=2,
        dropout=0.3,
        batch_size=64,
        max_length=14,
        lr=1e-3,
        lambda_kl_pattern=0.5,
        lambda_kl_char=0.1,
        lambda_pattern_multi=3.0,
        lambda_pattern_adv=0.3,
        lambda_char_adv=0.3,
        lambda_char_content=3.0,
        lambda_club=0.3,
        min_logvar=-10.0,
        max_logvar=4.0,
        free_bits=0.0,
        temperature=1.0,
        top_p=0.9,
        grad_clip_norm=1.0,
    )

    try:
        for f in [VOCAB_FILE, DATA_FILE, TEST_FILE]:
            if not os.path.exists(f):
                logger.error(f"文件不存在: {f}")
                return

        model, eval_results = train_A8_hybrid(
            DATA_FILE, VOCAB_FILE, TEST_FILE, SAVE_DIR, config, DEVICE
        )

        logger.info("\n=== 訓練完成 ===")

    except Exception as e:
        logger.error(f"程序執行失敗: {e}")
        raise
    finally:
        force_cleanup()


if __name__ == "__main__":
    main()

"""
VAEPasstoken - reproduction version based on Yang et al. 2022
"VAEPass: A lightweight passwords guessing model based on variational auto-encoder"
Computers & Security 114 (2022) 102587

Main settings:
- Encoder: 2 GCNN blocks, hidden=512
- Decoder: 1 GCNN block, hidden=512
- Latent dim: 128
- Max length: 12 (character-level), 9 (token-level)
- Token: l=4, t=0.25%
- KL annealing: cyclical cosine schedule
- Optimizer: Adam lr=1e-3
- 80% train / 20% test
"""

import os
import json
import math
import time
import logging
from collections import Counter
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ===========================================================
# 1. TOKEN extraction: Algorithm 2 + Algorithm 3
# ===========================================================

def _char_class(ch: str) -> str:
    if ch.isalpha():
        return "L"
    if ch.isdigit():
        return "D"
    return "S"


def divide_password_lsd(password: str) -> List[str]:
    """
    Divide a password into Letter / Symbol / Digit segments.
    Example: "love123!" -> ["love", "123", "!"]
    """
    if not password:
        return []

    segments = []
    current = password[0]

    for ch in password[1:]:
        if _char_class(ch) == _char_class(current[-1]):
            current += ch
        else:
            segments.append(current)
            current = ch

    segments.append(current)
    return segments


def extract_tokens(passwords: List[str], l: int = 4, t: float = 0.0025) -> List[str]:
    """
    Extract frequent character combinations as tokens.

    Args:
        passwords: training passwords
        l: maximum token length, default 4
        t: frequency threshold, default 0.25% = 0.0025

    Returns:
        token list sorted by frequency descending, then length descending
    """
    char_combs = []

    for pw in passwords:
        segments = divide_password_lsd(pw)

        for sub in segments:
            if len(sub) > l:
                for i in range(len(sub) - l + 1):
                    char_combs.append(sub[i:i + l])
            else:
                char_combs.append(sub)

    count_combs = Counter(char_combs)
    threshold = len(passwords) * t

    tokens = [comb for comb, count in count_combs.items() if count >= threshold]
    tokens.sort(key=lambda x: (-count_combs[x], -len(x)))

    logger.info(f"Extracted {len(tokens)} tokens with l={l}, t={t}")
    return tokens


def partition_password(password: str, tokens: List[str]) -> List[str]:
    """
    Partition a password into tokens and remaining single characters.
    Greedy matching from left to right according to sorted token list.
    """
    if not tokens:
        return list(password)

    pieces = []
    i = 0

    while i < len(password):
        matched = None

        for tok in tokens:
            if password.startswith(tok, i):
                matched = tok
                break

        if matched is not None:
            pieces.append(matched)
            i += len(matched)
        else:
            pieces.append(password[i])
            i += 1

    return pieces


# ===========================================================
# 2. Tokenizer
# ===========================================================

class VAEPassTokenizer:
    """
    Supports character-level and token-level representation.

    Special tokens:
    <PAD>=0, <BOS>=1, <EOS>=2, <UNK>=3
    """

    PAD, BOS, EOS, UNK = 0, 1, 2, 3
    SPECIAL = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]

    def __init__(self, tokens: Optional[List[str]] = None):
        self.use_tokens = tokens is not None and len(tokens) > 0
        self.tokens = tokens or []

        printable_chars = [chr(i) for i in range(32, 127)]

        seen = set()
        vocab_items = []

        for item in self.SPECIAL + printable_chars + self.tokens:
            if item not in seen:
                seen.add(item)
                vocab_items.append(item)

        self.vocab = {item: idx for idx, item in enumerate(vocab_items)}
        self.inv_vocab = {idx: item for item, idx in self.vocab.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, password: str) -> List[int]:
        if self.use_tokens:
            pieces = partition_password(password, self.tokens)
        else:
            pieces = list(password)

        ids = [self.BOS]
        ids.extend(self.vocab.get(p, self.UNK) for p in pieces)
        ids.append(self.EOS)
        return ids

    def decode(self, ids: List[int]) -> str:
        pieces = []

        for i in ids:
            if i == self.EOS:
                break
            if i in (self.PAD, self.BOS, self.UNK):
                continue
            pieces.append(self.inv_vocab.get(i, ""))

        return "".join(pieces)

    def save(self, path: str):
        data = {
            "vocab": self.vocab,
            "tokens": self.tokens,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "VAEPassTokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        obj = cls.__new__(cls)
        obj.tokens = data["tokens"]
        obj.use_tokens = len(obj.tokens) > 0
        obj.vocab = data["vocab"]
        obj.inv_vocab = {v: k for k, v in obj.vocab.items()}
        return obj


# ===========================================================
# 3. Dataset
# ===========================================================

class PasswordDataset(Dataset):
    """
    Password dataset with padding.
    max_length excludes BOS/EOS.
    """

    def __init__(
        self,
        passwords: List[str],
        tokenizer: VAEPassTokenizer,
        max_length: int = 9,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data: List[torch.Tensor] = []

        skipped = 0

        for pw in passwords:
            ids = tokenizer.encode(pw)
            content_len = len(ids) - 2

            if content_len > max_length:
                skipped += 1
                continue

            padded = ids + [tokenizer.PAD] * (max_length + 2 - len(ids))
            self.data.append(torch.tensor(padded, dtype=torch.long))

        logger.info(f"Dataset: {len(self.data):,} samples, skipped {skipped:,}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# ===========================================================
# 4. GCNN block
# ===========================================================

class GCNNBlock(nn.Module):
    """
    Gated Convolutional Neural Network block.

    h_l(X) = sigmoid(X * W + b) odot (X * V + c)
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        causal: bool = False,
    ):
        super().__init__()

        self.causal = causal
        self.pad = kernel_size - 1 if causal else kernel_size // 2

        self.conv_gate = nn.Conv1d(
            in_ch,
            out_ch,
            kernel_size,
            padding=self.pad,
        )
        self.conv_value = nn.Conv1d(
            in_ch,
            out_ch,
            kernel_size,
            padding=self.pad,
        )
        self.residual = (
            nn.Conv1d(in_ch, out_ch, 1)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.conv_gate(x)
        value = self.conv_value(x)

        if self.causal and self.pad > 0:
            gate = gate[:, :, :-self.pad]
            value = value[:, :, :-self.pad]

        out = torch.sigmoid(gate) * value
        res = self.residual(x)

        if res.size(2) != out.size(2):
            res = res[:, :, :out.size(2)]

        return out + res


# ===========================================================
# 5. Encoder
# ===========================================================

class VAEPassEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_dim: int,
        hidden_dim: int,
        latent_dim: int,
        pad_id: int,
        num_blocks: int = 2,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            emb_dim,
            padding_idx=pad_id,
        )

        blocks = []
        in_ch = emb_dim

        for _ in range(num_blocks):
            blocks.append(GCNNBlock(in_ch, hidden_dim, causal=False))
            in_ch = hidden_dim

        self.gcnn_blocks = nn.Sequential(*blocks)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.pad_id = pad_id

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.embedding(x)          # [B, L, E]
        h = emb.transpose(1, 2)          # [B, E, L]
        h = self.gcnn_blocks(h)          # [B, H, L]

        mask = (x != self.pad_id).float().unsqueeze(1)
        h_sum = (h * mask).sum(dim=2)
        h_count = mask.sum(dim=2).clamp(min=1)
        h_pool = h_sum / h_count

        mu = self.fc_mu(h_pool)
        logvar = self.fc_logvar(h_pool).clamp(-10, 10)

        return mu, logvar


# ===========================================================
# 6. Decoder
# ===========================================================

class VAEPassDecoder(nn.Module):
    """
    Non-autoregressive decoder:
    z -> linear -> hidden sequence -> GCNN -> softmax logits
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        latent_dim: int,
        max_seq_len: int,
        num_blocks: int = 1,
    ):
        super().__init__()

        self.max_seq_len = max_seq_len
        self.z_to_seq = nn.Linear(latent_dim, hidden_dim * max_seq_len)

        blocks = []
        for _ in range(num_blocks):
            blocks.append(GCNNBlock(hidden_dim, hidden_dim, causal=False))

        self.gcnn_blocks = nn.Sequential(*blocks)
        self.output_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        batch_size = z.size(0)

        h = self.z_to_seq(z)
        h = h.view(batch_size, -1, self.max_seq_len)

        h = self.gcnn_blocks(h)
        h = h.transpose(1, 2)

        logits = self.output_proj(h)
        return logits


# ===========================================================
# 7. VAEPass-token model
# ===========================================================

class VAEPassToken(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 128,
        hidden_dim: int = 512,
        latent_dim: int = 128,
        max_seq_len: int = 11,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
        unk_id: int = 3,
    ):
        super().__init__()

        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = unk_id
        self.max_seq_len = max_seq_len

        self.encoder = VAEPassEncoder(
            vocab_size=vocab_size,
            emb_dim=emb_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pad_id=pad_id,
            num_blocks=2,
        )

        self.decoder = VAEPassDecoder(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            max_seq_len=max_seq_len,
            num_blocks=1,
        )

    def reparameterize(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std

        return mu

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decoder(z)
        return logits, mu, logvar

    @torch.no_grad()
    def generate(
        self,
        n: int,
        device: torch.device,
        temperature: float = 1.0,
        top_k: int = 30,
    ) -> torch.Tensor:
        self.eval()

        latent_dim = self.encoder.fc_mu.out_features
        z = torch.randn(n, latent_dim, device=device)

        logits = self.decoder(z)
        logits = logits / max(temperature, 1e-8)

        # Force the first position to be BOS.
        logits[:, 0, :] = -1e9
        logits[:, 0, self.bos_id] = 0.0

        # Later positions should not generate PAD, BOS, or UNK.
        logits[:, 1:, self.pad_id] = -1e9
        logits[:, 1:, self.bos_id] = -1e9
        logits[:, 1:, self.unk_id] = -1e9

        if top_k > 0:
            k = min(top_k, logits.size(-1))
            for pos in range(logits.size(1)):
                lgt = logits[:, pos, :]
                topk_vals = torch.topk(lgt, k, dim=-1).values[:, -1:]
                logits[:, pos, :] = lgt.masked_fill(lgt < topk_vals, -1e9)

        probs = F.softmax(logits, dim=-1)

        batch_size, seq_len, vocab_size = probs.shape
        sampled = torch.multinomial(
            probs.view(batch_size * seq_len, vocab_size),
            num_samples=1,
        ).view(batch_size, seq_len)

        return sampled


# ===========================================================
# 8. Loss and KL annealing
# ===========================================================

def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    VAE loss:
    reconstruction loss + beta * KL divergence
    """

    batch_size, seq_len, vocab_size = logits.shape

    recon = F.cross_entropy(
        logits.reshape(batch_size * seq_len, vocab_size),
        targets.reshape(batch_size * seq_len),
        ignore_index=pad_id,
        reduction="mean",
    )

    # Correct KL form:
    # sum over latent dimensions, then average over batch.
    kl = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp(),
        dim=1,
    ).mean()

    total = recon + beta * kl

    return total, recon, kl


# def sigmoid_beta(iteration: int, k: float = 0.0025, x0: int = 2500) -> float:
#     """
#     Sigmoid KL warmup:
#     beta(t) = 1 / (1 + exp(-k * (t - x0)))
#     """
#     return 1.0 / (1.0 + math.exp(-k * (iteration - x0)))


def cosine_annealing_kl_beta(
    iteration: int,
    cycle_length: int = 98000,
    beta_max: float = 1.0,
    beta_min: float = 0.1,
) -> float:
    """
    週期性餘弦退火排程 KL 權重 beta，從 beta_min 升至 beta_max。
    預設 cycle_length=98000，每個 Epoch 約完成 4 個週期。
    """
    position_in_cycle = iteration % cycle_length
    cosine_factor = 0.5 * (
        1 + np.cos(np.pi * position_in_cycle / cycle_length)
    )
    beta = beta_min + (beta_max - beta_min) * (1 - cosine_factor)
    return float(beta)


# ===========================================================
# 9. Training
# ===========================================================

@dataclass
class TrainConfig:
    train_file: str = ""
    test_file: str = ""
    save_dir: str = "vaepass_token_model"

    hidden_dim: int = 512
    latent_dim: int = 128
    emb_dim: int = 128
    max_length: int = 9
    token_l: int = 4
    token_t: float = 0.0025

    batch_size: int = 64
    lr: float = 1e-3
    epochs: int = 30
    kl_cycle_length: int = 98000
    kl_beta_max: float = 1.0
    kl_beta_min: float = 0.1

    early_stop_patience: int = 3
    early_stop_min_delta: float = 1e-4

    device: str = "cuda"
    num_workers: int = 0


def load_passwords(path: str, max_char_len: int = 12) -> List[str]:
    passwords = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            pw = line.strip()

            if pw and pw.isascii() and 1 <= len(pw) <= max_char_len:
                passwords.append(pw)

    return passwords


def load_rockyou(
    train_file: str,
    test_file: str,
    max_len: int = 12,
) -> Tuple[List[str], List[str]]:
    train_set = load_passwords(train_file, max_len)
    test_set = load_passwords(test_file, max_len)

    logger.info(f"Train set: {len(train_set):,} / Test set: {len(test_set):,}")

    return train_set, test_set


def filter_passwords_by_token_length(
    passwords: List[str],
    tokenizer: VAEPassTokenizer,
    max_length: int,
) -> List[str]:
    filtered = []
    skipped = 0

    for pw in passwords:
        content_len = len(tokenizer.encode(pw)) - 2

        if 1 <= content_len <= max_length:
            filtered.append(pw)
        else:
            skipped += 1

    logger.info(
        f"Token-length filter <= {max_length}: "
        f"kept {len(filtered):,}, skipped {skipped:,}"
    )

    return filtered


def train(cfg: TrainConfig):
    os.makedirs(cfg.save_dir, exist_ok=True)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    train_pws, test_pws = load_rockyou(cfg.train_file, cfg.test_file)

    logger.info("Extracting tokens...")
    tokens = extract_tokens(train_pws, l=cfg.token_l, t=cfg.token_t)

    tokenizer = VAEPassTokenizer(tokens)
    tokenizer.save(os.path.join(cfg.save_dir, "tokenizer.json"))
    logger.info(f"Vocab size: {tokenizer.vocab_size}")

    train_pws = filter_passwords_by_token_length(
        train_pws,
        tokenizer,
        cfg.max_length,
    )
    test_pws = filter_passwords_by_token_length(
        test_pws,
        tokenizer,
        cfg.max_length,
    )

    max_seq_len = cfg.max_length + 2

    train_ds = PasswordDataset(
        train_pws,
        tokenizer,
        max_length=cfg.max_length,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = VAEPassToken(
        vocab_size=tokenizer.vocab_size,
        emb_dim=cfg.emb_dim,
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        max_seq_len=max_seq_len,
        pad_id=tokenizer.PAD,
        bos_id=tokenizer.BOS,
        eos_id=tokenizer.EOS,
        unk_id=tokenizer.UNK,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    global_step = 0
    best_loss = float("inf")
    no_improve_cnt = 0

    n_batches = len(train_loader)

    for epoch in range(1, cfg.epochs + 1):
        model.train()

        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_kl = 0.0

        t0 = time.time()

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{cfg.epochs}",
            leave=True,
        )

        for batch in pbar:
            batch = batch.to(device)

            logits, mu, logvar = model(batch)

            # beta = sigmoid_beta(global_step, cfg.kl_k, cfg.kl_x0)
            beta = cosine_annealing_kl_beta(
                global_step,
                cfg.kl_cycle_length,
                cfg.kl_beta_max,
                cfg.kl_beta_min,
            )
            loss, recon, kl = compute_loss(
                logits=logits,
                targets=batch,
                mu=mu,
                logvar=logvar,
                beta=beta,
                pad_id=tokenizer.PAD,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_recon += recon.item()
            epoch_kl += kl.item()
            global_step += 1

            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                recon=f"{recon.item():.4f}",
                kl=f"{kl.item():.4f}",
                beta=f"{beta:.3f}",
            )

        avg_loss = epoch_loss / max(n_batches, 1)
        avg_recon = epoch_recon / max(n_batches, 1)
        avg_kl = epoch_kl / max(n_batches, 1)
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch:3d}/{cfg.epochs} | "
            f"Loss={avg_loss:.4f} "
            f"Recon={avg_recon:.4f} "
            f"KL={avg_kl:.4f} | "
            f"beta={cosine_annealing_kl_beta(global_step, cfg.kl_cycle_length, cfg.kl_beta_max, cfg.kl_beta_min):.4f} | "
            f"Time={elapsed:.1f}s"
        )

        if avg_loss < best_loss - cfg.early_stop_min_delta:
            best_loss = avg_loss
            no_improve_cnt = 0

            ckpt_path = os.path.join(cfg.save_dir, "best_model.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": best_loss,
                    "config": cfg.__dict__,
                },
                ckpt_path,
            )
            logger.info(f"Saved best model -> {ckpt_path}")
        else:
            no_improve_cnt += 1
            logger.info(
                f"Early stopping counter: "
                f"{no_improve_cnt}/{cfg.early_stop_patience}"
            )

            if no_improve_cnt >= cfg.early_stop_patience:
                logger.info(f"Early stopping triggered. Best loss={best_loss:.4f}")
                break

        if epoch % 5 == 0:
            ckpt_path = os.path.join(cfg.save_dir, f"epoch_{epoch}.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

    logger.info("Training finished.")
    return model, tokenizer, test_pws


# ===========================================================
# 10. Evaluation: FHR + UHR
# ===========================================================

def evaluate_all_budgets(
    model: VAEPassToken,
    tokenizer: VAEPassTokenizer,
    test_passwords: List[str],
    device: torch.device,
    max_generate: int = 100_000_000,
    gen_batch: int = 2048,
    temperature: float = 1.0,
    top_k: int = 30,
    save_csv: str = "vaepass_results.csv",
) -> Dict:
    """
    Generate passwords up to max_generate and record metrics at 10^1 ~ 10^8.

    FHR = sum(freq_T(p) for p in G) / |T|
    UHR = |G intersect T_unique| / |T_unique|
    """
    import csv

    model.eval()

    test_counter = Counter(test_passwords)
    test_unique = set(test_passwords)

    total_test = len(test_passwords)
    total_test_unique = len(test_unique)

    checkpoints = [10 ** i for i in range(1, 9)]
    results = {}

    generated_counter = Counter()
    total_generated = 0
    cp_idx = 0

    logger.info(f"Start generation, max={max_generate:,}")
    logger.info(f"Test set: {total_test:,} samples / {total_test_unique:,} unique")
    logger.info(f"Checkpoints: {checkpoints}")

    with torch.no_grad():
        for i in range(0, max_generate, gen_batch):
            batch_size = min(gen_batch, max_generate - i)

            sampled_ids = model.generate(
                n=batch_size,
                device=device,
                temperature=temperature,
                top_k=top_k,
            )

            for ids in sampled_ids:
                pw = tokenizer.decode(ids.tolist())

                if pw:
                    generated_counter[pw] += 1
                    total_generated += 1

                while cp_idx < len(checkpoints) and total_generated >= checkpoints[cp_idx]:
                    cp = checkpoints[cp_idx]
                    _record(
                        results=results,
                        cp=cp,
                        gen_counter=generated_counter,
                        test_counter=test_counter,
                        test_unique=test_unique,
                        total_test=total_test,
                        total_test_unique=total_test_unique,
                        total_generated=total_generated,
                    )
                    cp_idx += 1

            if total_generated >= max_generate:
                break

    while cp_idx < len(checkpoints):
        cp = checkpoints[cp_idx]
        if total_generated > 0:
            _record(
                results=results,
                cp=cp,
                gen_counter=generated_counter,
                test_counter=test_counter,
                test_unique=test_unique,
                total_test=total_test,
                total_test_unique=total_test_unique,
                total_generated=total_generated,
            )
        cp_idx += 1

    _print_table(results)
    _save_csv(results, save_csv)

    return results


def _record(
    results: Dict,
    cp: int,
    gen_counter: Counter,
    test_counter: Counter,
    test_unique: set,
    total_test: int,
    total_test_unique: int,
    total_generated: int,
):
    gen_set = set(gen_counter.keys())

    fhr_hits = sum(test_counter[p] for p in gen_set if p in test_counter)
    fhr = fhr_hits / max(total_test, 1) * 100

    uhr_hits = len(gen_set & test_unique)
    uhr = uhr_hits / max(total_test_unique, 1) * 100

    uniqueness = len(gen_set) / max(total_generated, 1)

    results[cp] = {
        "budget": cp,
        "generated": total_generated,
        "fhr_hits": fhr_hits,
        "fhr": fhr,
        "uhr_hits": uhr_hits,
        "uhr": uhr,
        "uniqueness": uniqueness,
    }

    logger.info(
        f"[10^{int(round(math.log10(cp)))}] "
        f"FHR={fhr:.2f}% ({fhr_hits:,}/{total_test:,}) "
        f"UHR={uhr:.2f}% ({uhr_hits:,}/{total_test_unique:,}) "
        f"Unique={uniqueness:.4f}"
    )


def _print_table(results: Dict):
    print("\n" + "=" * 80)
    print(
        f"{'Budget':>12} "
        f"{'FHR Hits':>12} "
        f"{'FHR (%)':>10} "
        f"{'UHR Hits':>12} "
        f"{'UHR (%)':>10} "
        f"{'Unique':>8}"
    )
    print("-" * 80)

    for cp in sorted(results.keys()):
        r = results[cp]
        print(
            f"{cp:>12,} "
            f"{r['fhr_hits']:>12,} "
            f"{r['fhr']:>10.4f} "
            f"{r['uhr_hits']:>12,} "
            f"{r['uhr']:>10.4f} "
            f"{r['uniqueness']:>8.4f}"
        )

    print("=" * 80)


def _save_csv(results: Dict, path: str):
    import csv

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "budget",
                "generated",
                "fhr_hits",
                "fhr",
                "uhr_hits",
                "uhr",
                "uniqueness",
            ],
        )
        writer.writeheader()

        for cp in sorted(results.keys()):
            writer.writerow(results[cp])

    logger.info(f"Saved results -> {path}")


# ===========================================================
# 11. Main
# ===========================================================

if __name__ == "__main__":
    cfg = TrainConfig(
        train_file=os.path.join("processed_data", "rockyou_train.txt"),
        test_file=os.path.join("processed_data", "rockyou_test.txt"),
        save_dir="vaepass_token_model",

        hidden_dim=512,
        latent_dim=128,
        emb_dim=128,

        max_length=9,
        token_l=4,
        token_t=0.0025,

        batch_size=64,
        lr=1e-3,
        epochs=1,
        kl_cycle_length=98000,
        kl_beta_max=1.0,
        kl_beta_min=0.1,
        device="cuda",
        num_workers=0,
    )

    model, tokenizer, test_pws = train(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = evaluate_all_budgets(
        model=model,
        tokenizer=tokenizer,
        test_passwords=test_pws,
        device=device,
        max_generate=100_000_000,
        gen_batch=2048,
        temperature=1.0,
        top_k=30,
        save_csv="vaepass_results.csv",
    )


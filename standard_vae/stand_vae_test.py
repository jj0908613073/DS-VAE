# evaluate_fhr_uhr.py

import os
import json
import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
from tqdm import tqdm
from typing import List, Dict, Tuple, Optional
from collections import Counter
from dataclasses import dataclass
import logging
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# =========================================================
# CharTokenizer
# =========================================================
class CharTokenizer:
    def __init__(self, vocab_file: str, add_bos_and_eos: bool = True):
        self.add_bos_and_eos = add_bos_and_eos
        self.bos_token = '<BOS>'
        self.eos_token = '<EOS>'
        self.pad_token = '<PAD>'
        self.unk_token = '<UNK>'
        self.sep_token = '<SEP>'

        if os.path.exists(vocab_file):
            with open(vocab_file, encoding="utf-8") as f:
                self.encoder = json.load(f)
        else:
            raise FileNotFoundError(f"Vocab file not found: {vocab_file}")

        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bos_token_id = self.encoder[self.bos_token]
        self.eos_token_id = self.encoder[self.eos_token]
        self.pad_token_id = self.encoder[self.pad_token]
        self.unk_token_id = self.encoder[self.unk_token]
        self.sep_token_id = self.encoder.get(self.sep_token, self.unk_token_id)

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
            else:
                chars.append(self.decoder.get(idx, self.unk_token))
        return "".join(chars)


# =========================================================
# VAE Model Definition
# =========================================================
@dataclass
class StandardVAEConfig:
    vocab_size: int = 95
    latent_dim: int = 128
    emb_dim: int = 128
    encoder_hidden: int = 256
    decoder_hidden: int = 256
    num_layers: int = 2
    dropout: float = 0.3
    max_length: int = 14
    temperature: float = 0.8
    top_p: float = 0.9
    min_logvar: float = -10.0
    max_logvar: float = 4.0


class StandardVAEEncoder(nn.Module):
    def __init__(self, config: StandardVAEConfig, pad_id: int):
        super().__init__()
        self.config = config
        self.pad_id = pad_id
        self.embedding = nn.Embedding(config.vocab_size, config.emb_dim, padding_idx=pad_id)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.gru = nn.GRU(config.emb_dim, config.encoder_hidden, num_layers=config.num_layers,
                         batch_first=True, dropout=config.dropout if config.num_layers > 1 else 0,
                         bidirectional=True)
        self.layer_norm = nn.LayerNorm(config.encoder_hidden * 2)
        self.attention = nn.Sequential(
            nn.Linear(config.encoder_hidden * 2, config.encoder_hidden),
            nn.Tanh(), nn.Dropout(config.dropout),
            nn.Linear(config.encoder_hidden, 1)
        )
        self.fc_mu = nn.Sequential(nn.Dropout(config.dropout),
                                   nn.Linear(config.encoder_hidden * 2, config.latent_dim))
        self.fc_logvar = nn.Sequential(nn.Dropout(config.dropout),
                                       nn.Linear(config.encoder_hidden * 2, config.latent_dim))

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


class StandardVAEDecoder(nn.Module):
    def __init__(self, config: StandardVAEConfig, pad_id: int, bos_id: int, eos_id: int,
                 unk_id: int = 1, sep_id: int = 4):
        super().__init__()
        self.config = config
        self.pad_id, self.bos_id, self.eos_id = pad_id, bos_id, eos_id
        self.forbidden_ids = [pad_id, bos_id, unk_id, sep_id]
        self.embedding = nn.Embedding(config.vocab_size, config.emb_dim, padding_idx=pad_id)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.latent_to_hidden = nn.Sequential(
            nn.Linear(config.latent_dim, config.decoder_hidden * 2),
            nn.BatchNorm1d(config.decoder_hidden * 2), nn.Tanh(),
            nn.Dropout(config.dropout),
            nn.Linear(config.decoder_hidden * 2, config.decoder_hidden * config.num_layers)
        )
        self.gru = nn.GRU(config.emb_dim + config.latent_dim, config.decoder_hidden,
                         num_layers=config.num_layers, batch_first=True,
                         dropout=config.dropout if config.num_layers > 1 else 0)
        self.layer_norm = nn.LayerNorm(config.decoder_hidden)
        self.output_projection = nn.Sequential(
            nn.Linear(config.decoder_hidden, config.decoder_hidden),
            nn.ReLU(), nn.Dropout(config.dropout),
            nn.Linear(config.decoder_hidden, config.vocab_size)
        )

    def init_hidden(self, z: torch.Tensor) -> torch.Tensor:
        batch_size = z.size(0)
        hidden_flat = self.latent_to_hidden(z)
        hidden = hidden_flat.view(batch_size, self.config.num_layers, self.config.decoder_hidden)
        return hidden.transpose(0, 1).contiguous()

    def forward(self, z: torch.Tensor, input_sequence: Optional[torch.Tensor] = None,
                max_length: int = 14, use_sampling: bool = False):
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


class StandardPasswordVAE(nn.Module):
    def __init__(self, config: StandardVAEConfig, pad_id: int, bos_id: int, eos_id: int,
                 unk_id: int = 1, sep_id: int = 4):
        super().__init__()
        self.config = config
        self.pad_id, self.bos_id, self.eos_id = pad_id, bos_id, eos_id
        self.encoder = StandardVAEEncoder(config, pad_id)
        self.decoder = StandardVAEDecoder(config, pad_id, bos_id, eos_id, unk_id, sep_id)

    def generate_samples(self, batch_size: int, device, max_length: int = 14, use_sampling: bool = True):
        z = torch.randn(batch_size, self.config.latent_dim, device=device)
        _, tokens = self.decoder(z, max_length=max_length, use_sampling=use_sampling)
        return tokens, z


# =========================================================
# FHR & UHR 評估器
# =========================================================
class FHRUHREvaluator:
    def __init__(self, model, tokenizer: CharTokenizer, test_file: str, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        logger.info("載入測試集並統計頻率...")
        self.test_password_freq = Counter()
        
        if os.path.exists(test_file):
            with open(test_file, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    pwd = line.strip()
                    if pwd:
                        self.test_password_freq[pwd] += 1
        
        self.test_passwords = set(self.test_password_freq.keys())
        self.total_test_freq = sum(self.test_password_freq.values())
        
        logger.info(f"載入測試集:")
        logger.info(f"   唯一密碼數: {len(self.test_passwords):,}")
        logger.info(f"   總頻率數: {self.total_test_freq:,}\n")
    
    def evaluate_random_sampling(self, budgets: List[int], output_file: str = "evaluation_fhr_uhr.csv"):
        logger.info("="*80)
        logger.info("開始評估：FHR & UHR")
        logger.info("="*80)
        logger.info(f"指標 1: FHR (Frequency-weighted Hit Rate)")
        logger.info(f"指標 2: UHR (Unique Hit Rate)")
        logger.info("="*80 + "\n")
        
        results = []
        
        for budget in budgets:
            logger.info(f"{'='*80}")
            logger.info(f" Budget: 10^{int(np.log10(budget))} = {budget:,}")
            logger.info(f"{'='*80}")
            
            start_time = time.time()
            passwords = self._generate_passwords(budget)
            metrics = self._compute_metrics(passwords)
            elapsed = time.time() - start_time
            
            result = {
                'budget': budget,
                'budget_exp': int(np.log10(budget)),
                'total_generated': metrics['total_generated'],
                'unique_generated': metrics['unique_generated'],
                'uniqueness': metrics['uniqueness'],
                'matches': metrics['matches'],
                'fhr': metrics['fhr'],
                'uhr': metrics['uhr'],
                'time_seconds': elapsed
            }
            
            results.append(result)
            
            logger.info(f"\n  結果:")
            logger.info(f"    生成總數: {result['total_generated']:,}")
            logger.info(f"    唯一密碼: {result['unique_generated']:,}")
            logger.info(f"    Uniqueness: {result['uniqueness']:.4f} ({result['uniqueness']*100:.2f}%)")
            logger.info(f"    匹配數量: {result['matches']:,}")
            logger.info(f"    【指標 1】FHR: {result['fhr']:.8f} ({result['fhr']*100:.6f}%)")
            logger.info(f"    【指標 2】UHR: {result['uhr']:.8f} ({result['uhr']*100:.6f}%)")
            logger.info(f"    耗時: {elapsed:.2f} 秒\n")
        
        self._save_results(results, output_file)
        self._print_summary(results)
        return results
    
    def _compute_metrics(self, passwords: List[str]) -> Dict:
        generated_unique = set(passwords)
        matches = generated_unique.intersection(self.test_passwords)
        total_matched_freq = sum(self.test_password_freq[pwd] for pwd in matches)
        fhr = total_matched_freq / self.total_test_freq if self.total_test_freq > 0 else 0
        uhr = len(matches) / len(self.test_passwords) if self.test_passwords else 0
        
        return {
            'total_generated': len(passwords),
            'unique_generated': len(generated_unique),
            'uniqueness': len(generated_unique) / len(passwords) if passwords else 0,
            'matches': len(matches),
            'fhr': fhr,
            'uhr': uhr
        }
    
    def _generate_passwords(self, num_samples: int) -> List[str]:
        passwords = []
        batch_size = 256
        
        with torch.no_grad():
            self.model.eval()
            pbar = tqdm(total=num_samples, desc="  Generating", unit="pwd")
            
            for i in range(0, num_samples, batch_size):
                current_batch = min(batch_size, num_samples - i)
                tokens, _ = self.model.generate_samples(current_batch, self.device, max_length=14, use_sampling=True)
                
                for j in range(current_batch):
                    token_seq = tokens[j].tolist()
                    if self.tokenizer.eos_token_id in token_seq:
                        eos_idx = token_seq.index(self.tokenizer.eos_token_id)
                        token_seq = token_seq[:eos_idx]
                    token_seq = [t for t in token_seq if t not in [self.tokenizer.pad_token_id, self.tokenizer.bos_token_id]]
                    pwd = self.tokenizer.decode(token_seq)
                    if pwd and len(pwd) <= 12:
                        passwords.append(pwd)
                
                pbar.update(current_batch)
            pbar.close()
        return passwords
    
    def _save_results(self, results: List[Dict], output_file: str):
        logger.info(f"保存結果到: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("Budget,Budget_Exp,Total_Generated,Unique_Generated,Uniqueness,Matches,FHR,UHR,Time_Seconds\n")
            for r in results:
                f.write(f"{r['budget']},{r['budget_exp']},{r['total_generated']},{r['unique_generated']},")
                f.write(f"{r['uniqueness']:.6f},{r['matches']},{r['fhr']:.10f},{r['uhr']:.10f},{r['time_seconds']:.2f}\n")
        logger.info(f"保存成功\n")
    
    def _print_summary(self, results: List[Dict]):
        logger.info("="*80)
        logger.info("評估總結")
        logger.info("="*80)
        logger.info("")
        logger.info("| Budget       | Uniqueness | FHR (頻率加權) | UHR (唯一) |")
        logger.info("|--------------|------------|----------------|------------|")
        for r in results:
            budget_str = f"10^{r['budget_exp']}"
            logger.info(f"| {budget_str:<12} | {r['uniqueness']*100:>9.2f}% | {r['fhr']*100:>13.6f}% | {r['uhr']*100:>9.6f}% |")
        logger.info("")
        logger.info("="*80)


# =========================================================
# Main
# =========================================================
def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_DIR = os.path.dirname(BASE_DIR)
    PROCESS_DATA_DIR = os.path.join(PROJECT_DIR, "processed_data")

    MODEL_PATH = os.path.join(BASE_DIR, "final_model.pth")
    VOCAB_FILE = os.path.join(PROCESS_DATA_DIR, "vocab.json")
    TEST_FILE  = os.path.join(PROCESS_DATA_DIR, "rockyou_test.txt")
    OUTPUT_FILE = os.path.join(BASE_DIR, "evaluation_fhr_uhr.csv")

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    BUDGETS = [10**1, 10**2, 10**3, 10**4, 10**5, 10**6, 10**7, 10**8]
    logger.info("="*80)
    logger.info("VAE 模型評估 - FHR & UHR")
    logger.info("="*80)
    logger.info(f"模型: {MODEL_PATH}")
    logger.info(f"測試集: {TEST_FILE}")
    logger.info(f"輸出: {OUTPUT_FILE}")
    logger.info(f"設備: {DEVICE}")
    logger.info("="*80 + "\n")
    
    if not os.path.exists(MODEL_PATH):
        logger.error(f"模型文件不存在: {MODEL_PATH}")
        return
    if not os.path.exists(TEST_FILE):
        logger.error(f"測試文件不存在: {TEST_FILE}")
        return
    
    logger.info("載入 Tokenizer...")
    tokenizer = CharTokenizer(VOCAB_FILE)
    logger.info(f"Vocab Size: {tokenizer.vocab_size}\n")
    
    logger.info("載入模型...")
    device = torch.device(DEVICE)
    
    # 創建模型並載入權重
    config = StandardVAEConfig(
        vocab_size=tokenizer.vocab_size,
        latent_dim=128,
        emb_dim=128,
        encoder_hidden=256,
        decoder_hidden=256,
        num_layers=2,
        dropout=0.3,
        max_length=14,
        temperature=0.8,
        top_p=0.9
    )

    model = StandardPasswordVAE(
        config,
        tokenizer.pad_token_id,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
        tokenizer.unk_token_id,
        tokenizer.sep_token_id,
    ).to(device)
    
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)

    # 根據你的存檔格式載入權重
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    logger.info("模型載入成功\n")
    
    evaluator = FHRUHREvaluator(model, tokenizer, TEST_FILE, device)
    results = evaluator.evaluate_random_sampling(BUDGETS, OUTPUT_FILE)
    
    logger.info("\n" + "="*80)
    logger.info("評估完成！")
    logger.info("="*80)
    logger.info(f"結果已保存到: {OUTPUT_FILE}")
    logger.info("="*80 + "\n")


if __name__ == "__main__":
    main()

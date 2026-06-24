"""
VAEPass 評估腳本（獨立於訓練）
載入已訓練好的模型，對指定測試集計算 FHR / UHR
"""

import os
import math
import csv
import logging
from collections import Counter
from typing import List, Dict

import torch

try:
    from .vaepassstrain import VAEPassToken, VAEPassTokenizer
except ImportError:
    from vaepassstrain import VAEPassToken, VAEPassTokenizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ===========================================================
# 載入模型
# ===========================================================

def load_model(model_dir: str, device) -> tuple:
    """從 model_dir 載入 tokenizer 與 best_model.pth"""
    tok_path   = os.path.join(model_dir, 'tokenizer.json')
    ckpt_path  = os.path.join(model_dir, 'best_model.pth')

    tokenizer = VAEPassTokenizer.load(tok_path)
    logger.info(f"Tokenizer 載入完成，詞彙表大小: {tokenizer.vocab_size}")

    ckpt   = torch.load(ckpt_path, map_location=device)
    cfg    = ckpt['config']
    logger.info(f"載入 checkpoint（epoch {ckpt['epoch']}，loss={ckpt['loss']:.4f}）")

    max_seq_len = cfg['max_length'] + 2
    model = VAEPassToken(
        vocab_size  = tokenizer.vocab_size,
        emb_dim     = cfg['emb_dim'],
        hidden_dim  = cfg['hidden_dim'],
        latent_dim  = cfg['latent_dim'],
        max_seq_len = max_seq_len,
        pad_id      = tokenizer.PAD,
        bos_id      = tokenizer.BOS,
        eos_id      = tokenizer.EOS,
        unk_id      = tokenizer.UNK,
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    logger.info("模型載入完成")
    return model, tokenizer, cfg


# ===========================================================
# 評估：FHR + UHR
# ===========================================================

def load_test_passwords(path: str, max_char_len: int = 12) -> List[str]:
    passwords = []
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            pw = line.strip()
            if pw and pw.isascii() and len(pw) <= max_char_len:
                passwords.append(pw)
    logger.info(f"測試集載入: {len(passwords):,} 筆（{len(set(passwords)):,} 唯一）")
    return passwords


def filter_passwords_by_token_length(passwords: List[str], tokenizer: VAEPassTokenizer,
                                     max_length: int) -> List[str]:
    filtered = []
    skipped = 0
    for pw in passwords:
        content_length = len(tokenizer.encode(pw)) - 2
        if 1 <= content_length <= max_length:
            filtered.append(pw)
        else:
            skipped += 1
    logger.info(
        f"Token-length filter <= {max_length}: kept {len(filtered):,}, skipped {skipped:,}"
    )
    return filtered


def evaluate(
        model_dir:    str,
        test_file:    str,
        max_generate: int   = 10_000_000,
        gen_batch:    int   = 2048,
        temperature:  float = 1.0,
        top_k:        int   = 30,
        save_csv:     str   = "vaepass_eval_results.csv",
        device_str:   str   = "cuda",
) -> Dict:
    device = torch.device(device_str if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用設備: {device}")

    model, tokenizer, cfg = load_model(model_dir, device)
    test_passwords = load_test_passwords(test_file, 12)
    test_passwords = filter_passwords_by_token_length(
        test_passwords, tokenizer, cfg['max_length']
    )

    test_counter    = Counter(test_passwords)
    test_unique     = set(test_passwords)
    total_test      = len(test_passwords)
    total_test_uniq = len(test_unique)

    checkpoints = [10**i for i in range(1, int(math.log10(max_generate)) + 1)]
    results, generated_counter = {}, Counter()
    total_generated, cp_idx = 0, 0

    logger.info(f"開始生成，最大 {max_generate:,} 個密碼")
    logger.info(f"Checkpoints: {checkpoints}")

    with torch.no_grad():
        for i in range(0, max_generate, gen_batch):
            bs     = min(gen_batch, max_generate - i)
            tokens = model.generate(bs, device, temperature=temperature, top_k=top_k)

            for t in tokens:
                pw = tokenizer.decode(t.tolist())
                if pw:
                    generated_counter[pw] += 1
                    total_generated += 1

                while cp_idx < len(checkpoints) and total_generated >= checkpoints[cp_idx]:
                    cp = checkpoints[cp_idx]
                    _record(results, cp, generated_counter,
                            test_counter, test_unique,
                            total_test, total_test_uniq, total_generated)
                    cp_idx += 1

            if total_generated >= max_generate:
                break

    while cp_idx < len(checkpoints):
        _record(results, checkpoints[cp_idx], generated_counter,
                test_counter, test_unique,
                total_test, total_test_uniq, total_generated)
        cp_idx += 1

    _print_table(results)
    _save_csv(results, save_csv)
    return results


def _record(results, cp, gen_counter, test_counter, test_unique,
            total_test, total_test_uniq, total_generated):
    gen_set  = set(gen_counter.keys())
    fhr_hits = sum(test_counter[p] for p in gen_set if p in test_counter)
    fhr      = fhr_hits / total_test * 100
    uhr_hits = len(gen_set & test_unique)
    uhr      = uhr_hits / total_test_uniq * 100
    uniqueness = len(gen_set) / max(total_generated, 1)
    results[cp] = dict(budget=cp, generated=total_generated,
                       fhr_hits=fhr_hits, fhr=fhr,
                       uhr_hits=uhr_hits, uhr=uhr,
                       uniqueness=uniqueness)
    logger.info(
        f"[10^{int(round(math.log10(cp)))}] "
        f"FHR={fhr:.2f}% ({fhr_hits:,}/{total_test:,})  "
        f"UHR={uhr:.2f}% ({uhr_hits:,}/{total_test_uniq:,})  "
        f"Unique={uniqueness:.4f}"
    )


def _print_table(results: Dict):
    print("\n" + "="*80)
    print(f"{'Budget':>12} {'FHR Hits':>12} {'FHR (%)':>10} {'UHR Hits':>12} {'UHR (%)':>10} {'Unique':>8}")
    print("-"*80)
    for cp in sorted(results.keys()):
        r = results[cp]
        print(f"{cp:>12,} {r['fhr_hits']:>12,} {r['fhr']:>10.4f} "
              f"{r['uhr_hits']:>12,} {r['uhr']:>10.4f} {r['uniqueness']:>8.4f}")
    print("="*80)


def _save_csv(results: Dict, path: str):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'budget', 'generated', 'fhr_hits', 'fhr', 'uhr_hits', 'uhr', 'uniqueness'
        ])
        writer.writeheader()
        for cp in sorted(results.keys()):
            writer.writerow(results[cp])
    logger.info(f"結果已儲存至 {path}")


# ===========================================================
# 主程式：修改這裡的路徑即可
# ===========================================================

if __name__ == '__main__':
    evaluate(
        model_dir    = "vaepass_token_model",          # 訓練好的模型資料夾
        test_file    = os.path.join("processed_data", "hotmail.txt"),
        max_generate = 100_000_000,
        gen_batch    = 2048,
        temperature  = 1.0,
        top_k        = 30,
        save_csv     = "vaepass_eval_results_hotmail.csv",
        device_str   = "cuda",
    )


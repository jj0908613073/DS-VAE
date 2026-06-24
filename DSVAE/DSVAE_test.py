import json
import logging
import os
import time
from collections import Counter
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from DSVAE_train import (
    A8_Hybrid_PasswordDSSVAE,
    CharTokenizer,
    PasswordPatternExtractor,
    SimplifiedDSSVAEConfig,
)


# =============================================================================
# 01. Logging And Torch Compatibility
# =============================================================================
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([SimplifiedDSSVAEConfig])

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# 02. Password Generation Helper
# =============================================================================
class PasswordTester:
    """Generate Password samples from a trained DS-VAE model."""

    def __init__(
        self,
        model: A8_Hybrid_PasswordDSSVAE,
        tokenizer: CharTokenizer,
        config: SimplifiedDSSVAEConfig,
        device: torch.device,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device

    def generate_passwords(self, num_samples: int, batch_size: int = 100) -> List[str]:
        passwords = []
        self.model.eval()

        with torch.no_grad():
            with tqdm(total=num_samples, desc="Generating", leave=False) as pbar:
                for i in range(0, num_samples, batch_size):
                    current_batch_size = min(batch_size, num_samples - i)
                    tokens, _, _ = self.model.generate_samples(
                        current_batch_size,
                        self.device,
                        max_length=self.config.max_length,
                    )

                    for j in range(current_batch_size):
                        token_seq = tokens[j].tolist()

                        if self.tokenizer.eos_token_id in token_seq:
                            eos_index = token_seq.index(self.tokenizer.eos_token_id)
                            token_seq = token_seq[:eos_index]

                        token_seq = [
                            token
                            for token in token_seq
                            if token
                            not in [
                                self.tokenizer.pad_token_id,
                                self.tokenizer.bos_token_id,
                            ]
                        ]

                        password = self.tokenizer.decode(token_seq)
                        if password and len(password) <= self.config.max_length:
                            passwords.append(password)

                    pbar.update(current_batch_size)

        return passwords


# =============================================================================
# 03. Test Set Loading
# =============================================================================
def load_test_set(test_file: str) -> Tuple[Set[str], Dict[str, int]]:
    """Load the test set as both a unique set and a frequency dictionary."""
    if not os.path.exists(test_file):
        raise FileNotFoundError(f"Test file not found: {test_file}")

    logger.info(f"Loading test set: {test_file}")
    test_passwords = []

    with open(test_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            password = line.strip()
            if password:
                test_passwords.append(password)

    test_freq = Counter(test_passwords)
    test_set = set(test_passwords)
    total_passwords = len(test_passwords)
    unique_passwords = len(test_set)
    duplicate_ratio = (total_passwords - unique_passwords) / total_passwords if total_passwords else 0.0

    logger.info("Test set statistics:")
    logger.info(f"  Total Passwords (|T|): {total_passwords:,}")
    logger.info(f"  Unique Passwords (|T_unique|): {unique_passwords:,}")
    logger.info(f"  Duplicate ratio: {duplicate_ratio:.2%}\n")

    return test_set, dict(test_freq)


# =============================================================================
# 04. FHR And UHR Metrics
# =============================================================================
def compute_fhr_uhr(generated_passwords: List[str], test_set: Set[str], test_freq: Dict[str, int]) -> Dict:
    """
    Compute FHR and UHR using unique generated guesses.

    FHR = frequency-weighted hit rate over the full test set.
    UHR = unique hit coverage over the unique test set.
    """
    total_test_passwords = sum(test_freq.values())

    if not generated_passwords:
        return {
            "total_generated": 0,
            "unique_generated": 0,
            "matches_in_test": 0,
            "fhr": 0.0,
            "uhr": 0.0,
            "uniqueness_ratio": 0.0,
            "test_set_size": len(test_set),
            "test_set_total_passwords": total_test_passwords,
            "freq_sum": 0,
        }

    unique_generated = set(generated_passwords)
    freq_sum = sum(test_freq.get(password, 0) for password in unique_generated)
    matches_unique = len(unique_generated.intersection(test_set))
    total_generated = len(generated_passwords)
    unique_generated_count = len(unique_generated)

    return {
        "total_generated": total_generated,
        "unique_generated": unique_generated_count,
        "matches_in_test": matches_unique,
        "fhr": freq_sum / total_test_passwords if total_test_passwords else 0.0,
        "uhr": matches_unique / len(test_set) if test_set else 0.0,
        "uniqueness_ratio": unique_generated_count / total_generated if total_generated else 0.0,
        "test_set_size": len(test_set),
        "test_set_total_passwords": total_test_passwords,
        "freq_sum": freq_sum,
    }


# =============================================================================
# 05. Checkpoint And Model Loading
# =============================================================================
def load_checkpoint(model_path: str, device: torch.device):
    """Load checkpoint from a trusted local file."""
    logger.info("Loading checkpoint with weights_only=False")
    return torch.load(model_path, map_location=device, weights_only=False)


def apply_checkpoint_config(config: SimplifiedDSSVAEConfig, checkpoint) -> SimplifiedDSSVAEConfig:
    """Align runtime config with architecture fields saved in the checkpoint."""
    if not isinstance(checkpoint, dict) or "config" not in checkpoint:
        return config

    checkpoint_config = checkpoint["config"]
    architecture_fields = [
        "vocab_size",
        "pattern_vocab_size",
        "latent_dim",
        "pattern_dim",
        "char_dim",
        "emb_dim",
        "encoder_hidden",
        "decoder_hidden",
        "num_layers",
        "dropout",
        "max_length",
        "min_logvar",
        "max_logvar",
        "temperature",
        "top_p",
    ]

    for field_name in architecture_fields:
        if hasattr(checkpoint_config, field_name):
            setattr(config, field_name, getattr(checkpoint_config, field_name))

    return config


def load_model(
    model_path: str,
    config: SimplifiedDSSVAEConfig,
    tokenizer: CharTokenizer,
    device: torch.device,
) -> A8_Hybrid_PasswordDSSVAE:
    """Build the model architecture and load trained weights."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    logger.info(f"Loading model: {model_path}")
    file_size = os.path.getsize(model_path) / (1024 * 1024)
    logger.info(f"  Model file size: {file_size:.2f} MB")

    checkpoint = load_checkpoint(model_path, device)
    config = apply_checkpoint_config(config, checkpoint)

    model = A8_Hybrid_PasswordDSSVAE(
        config,
        tokenizer.pad_token_id,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
        tokenizer.unk_token_id,
        tokenizer.sep_token_id,
    ).to(device)

    try:
        if isinstance(checkpoint, dict):
            logger.info(f"  Checkpoint keys: {list(checkpoint.keys())}")
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            logger.warning(f"Missing keys ({len(missing)}): {missing[:5]}")
        if unexpected:
            logger.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}")
    except Exception as error:
        logger.error(f"Failed to load model weights: {error}")
        model_keys = set(model.state_dict().keys())
        ckpt_keys = set(state_dict.keys()) if isinstance(state_dict, dict) else set()
        if ckpt_keys:
            missing = model_keys - ckpt_keys
            unexpected = ckpt_keys - model_keys
            if missing:
                logger.error(f"Missing keys (first 10): {list(missing)[:10]}")
            if unexpected:
                logger.error(f"Unexpected keys (first 10): {list(unexpected)[:10]}")
        raise RuntimeError(f"Could not load model weights: {error}")

    model.eval()
    total_params = sum(param.numel() for param in model.parameters())
    logger.info(f"Model loaded. Parameters: {total_params:,}\n")
    return model


# =============================================================================
# 06. Evaluation Loop
# =============================================================================
def run_single_test(
    tester: PasswordTester,
    test_set: Set[str],
    test_freq: Dict[str, int],
    num_samples: int,
    batch_size: int,
) -> Dict:
    logger.info(f"Generating {num_samples:,} Passwords")

    start_time = time.time()
    generated_passwords = tester.generate_passwords(num_samples, batch_size)
    results = compute_fhr_uhr(generated_passwords, test_set, test_freq)
    elapsed_time = time.time() - start_time

    results["elapsed_time"] = elapsed_time
    results["passwords_per_second"] = results["total_generated"] / elapsed_time if elapsed_time > 0 else 0

    logger.info("Result:")
    logger.info(f"  Time: {elapsed_time:.2f}s ({results['passwords_per_second']:.0f} pwd/s)")
    logger.info(f"  Total generated: {results['total_generated']:,}")
    logger.info(f"  Unique generated: {results['unique_generated']:,} ({results['uniqueness_ratio']:.2%})")
    logger.info(f"  Unique hits: {results['matches_in_test']:,}")
    logger.info(f"  FHR: {results['fhr']:.6f} ({results['fhr'] * 100:.4f}%)")
    logger.info(f"  UHR: {results['uhr']:.6f} ({results['uhr'] * 100:.4f}%)\n")

    return results


# =============================================================================
# 07. Result Writers
# =============================================================================
def save_results_csv(all_results: List[Dict], output_file: str):
    pd.DataFrame(all_results).to_csv(output_file, index=False, encoding="utf-8")
    logger.info(f"Saved CSV: {output_file}")


def save_results_json(all_results: List[Dict], output_file: str):
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved JSON: {output_file}")

# =============================================================================
# 08. Main Entry Point
# =============================================================================
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(base_dir)
    process_data_dir = os.path.join(project_dir, "processed_data")

    model_path = os.path.join(base_dir, "A8_hybrid_decoder_v2", "A8_hybrid_multipattern1.pth")
    vocab_file = os.path.join(process_data_dir, "vocab.json")
    test_file = os.path.join(process_data_dir, "rockyou_test.txt")
    pattern_vocab_file = os.path.join(base_dir, "A8_hybrid_decoder_v2", "pattern_vocab_a8_hybrid.json")
    output_dir = os.path.join(base_dir, "batch_test_results_A8_hybrid")

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 512 if device_name == "cuda" else 128
    test_sizes = [
        10**1,
        10**2,
        10**3,
        10**4,
        10**5,
        10**6,
        10**7,
        10**8,
    ]

    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 100)
    logger.info("A8 Hybrid DS-VAE Evaluation")
    logger.info("=" * 100)
    logger.info(f"Model: {model_path}")
    logger.info(f"Vocab: {vocab_file}")
    logger.info(f"Test set: {test_file}")
    logger.info(f"Pattern vocab: {pattern_vocab_file}")
    logger.info(f"Output dir: {output_dir}")
    logger.info(f"Budgets: {test_sizes[0]:,} to {test_sizes[-1]:,}")
    logger.info(f"Device: {device_name}")
    logger.info("=" * 100 + "\n")

    tokenizer = CharTokenizer(vocab_file)
    logger.info(f"Tokenizer loaded. Vocab size: {tokenizer.vocab_size}\n")

    config = SimplifiedDSSVAEConfig(
        vocab_size=tokenizer.vocab_size,
        pattern_vocab_size=7395,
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
        min_logvar=-10.0,
        max_logvar=4.0,
        temperature=0.8,
        top_p=0.9,
    )

    if os.path.exists(pattern_vocab_file):
        pattern_extractor = PasswordPatternExtractor()
        pattern_extractor.load_vocab(pattern_vocab_file)
        config.pattern_vocab_size = pattern_extractor.vocab_size
        logger.info(f"Pattern vocab loaded. Size: {config.pattern_vocab_size}\n")
    else:
        logger.warning("Pattern vocab file was not found. Using the default pattern_vocab_size.")

    device = torch.device(device_name)
    model = load_model(model_path, config, tokenizer, device)

    test_set, test_freq = load_test_set(test_file)

    tester = PasswordTester(model, tokenizer, config, device)
    all_results = []

    logger.info("=" * 100)
    logger.info("Starting evaluation")
    logger.info("=" * 100 + "\n")

    for index, num_samples in enumerate(test_sizes, 1):
        logger.info(f"[{index}/{len(test_sizes)}] Budget: 10^{int(np.log10(num_samples))} = {num_samples:,}")
        logger.info("-" * 100)

        try:
            result = run_single_test(tester, test_set, test_freq, num_samples, batch_size)
            result["num_samples"] = num_samples
            result["test_level"] = f"10^{int(np.log10(num_samples))}"
            all_results.append(result)
        except Exception as error:
            logger.exception(f"Evaluation failed at budget {num_samples:,}: {error}")
            continue

        logger.info("=" * 100 + "\n")

    csv_file = os.path.join(output_dir, "batch_test_results.csv")
    json_file = os.path.join(output_dir, "batch_test_results.json")

    save_results_csv(all_results, csv_file)
    save_results_json(all_results, json_file)

    logger.info("\n" + "=" * 100)
    logger.info("Evaluation complete")
    logger.info("=" * 100)
    logger.info(f"Completed budgets: {len(all_results)}/{len(test_sizes)}")
    logger.info(f"Results saved in: {output_dir}")

    if all_results:
        df = pd.DataFrame(all_results)
        logger.info(f"Best FHR: {df['fhr'].max():.6f} at budget {df.loc[df['fhr'].idxmax(), 'num_samples']:,}")
        logger.info(f"Best UHR: {df['uhr'].max():.6f} at budget {df.loc[df['uhr'].idxmax(), 'num_samples']:,}")
        logger.info(f"Max unique hits: {df['matches_in_test'].max():,}")
        logger.info(f"Average uniqueness: {df['uniqueness_ratio'].mean():.2%}")
    logger.info("=" * 100 + "\n")


if __name__ == "__main__":
    main()

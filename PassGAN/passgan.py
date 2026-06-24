import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset
import json
from tqdm import tqdm
import numpy as np
import pandas as pd
import pickle
import time
import argparse
import collections as _collections

# =============================================================================
# 01. Data Source Configuration
# =============================================================================
_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(_BASE, "processed_data")
TRAIN_FILE = os.path.join(PROCESSED_DATA_DIR, "rockyou_train.txt")
TEST_FILE = os.path.join(PROCESSED_DATA_DIR, "rockyou_test.txt")
VOCAB_FILE = os.path.join(PROCESSED_DATA_DIR, "vocab.json")
# All PassGAN modes read from processed_data by default.
# - Original PassGAN: builds a dynamic charmap from TRAIN_FILE.
# - Vocab.json PassGAN: uses VOCAB_FILE for tokenizer ids.
# - Evaluation: uses TEST_FILE and DS-VAE-aligned FHR/UHR formulas.

# =============================================================================
# 02. Original PassGAN Data Utilities
# =============================================================================

def load_dataset(path, max_length, max_vocab_size=2048):
    """Load data matching the original PassGAN utils.load_dataset exactly.

    Returns lines as tuples of characters (not integer indices), so that
    NgramLanguageModel receives the same type as generated decoded samples.
    charmap: {'unk':0, char:idx, ...} frequency-sorted, backtick is padding.
    inv_charmap: dict {idx: char} for compatibility with the rest of the code.
    """
    lines = []
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.rstrip('\n')
            line = tuple(line)
            if len(line) > max_length:
                continue  # skip lines that exceed max_length (matches original)
            # right-pad with backtick to max_length (matches original)
            lines.append(line + (('`',) * (max_length - len(line))))

    np.random.shuffle(lines)

    counts = _collections.Counter(char for line in lines for char in line)

    # index 0 reserved for 'unk', then frequency-sorted (matches original)
    charmap = {'unk': 0}
    inv_charmap_list = ['unk']
    for char, _ in counts.most_common(max_vocab_size - 1):
        if char not in charmap:
            charmap[char] = len(inv_charmap_list)
            inv_charmap_list.append(char)

    filtered_lines = []
    for line in lines:
        filtered_line = []
        for char in line:
            filtered_line.append(char if char in charmap else 'unk')
        filtered_lines.append(tuple(filtered_line))

    inv_charmap = {i: c for i, c in enumerate(inv_charmap_list)}
    print(f"Loaded {len(filtered_lines)} lines in dataset")
    return filtered_lines, charmap, inv_charmap


class NgramLanguageModel:
    """N-gram language model matching the original PassGAN utils.py exactly."""

    def __init__(self, n, samples, tokenize=False):
        self._n = n
        self._ngram_counts = _collections.defaultdict(int)
        self._total_ngrams = 0
        for ngram in self._iter_ngrams(samples):
            self._ngram_counts[ngram] += 1
            self._total_ngrams += 1

    def _iter_ngrams(self, samples):
        n = self._n
        for sample in samples:
            for i in range(len(sample) - n + 1):
                yield sample[i:i + n]

    def unique_ngrams(self):
        return set(self._ngram_counts.keys())

    def log_likelihood(self, ngram):
        if ngram not in self._ngram_counts:
            return -np.inf
        return np.log(self._ngram_counts[ngram]) - np.log(self._total_ngrams)

    def js_with(self, p):
        """Jensen-Shannon divergence in log-space, matching original PassGAN."""
        # KL(p || m) where m = 0.5*(p+q), iterated over p's support
        log_p = np.array([p.log_likelihood(ng) for ng in p.unique_ngrams()])
        log_q = np.array([self.log_likelihood(ng) for ng in p.unique_ngrams()])
        log_m = np.logaddexp(log_p - np.log(2), log_q - np.log(2))
        kl_p_m = np.sum(np.exp(log_p) * (log_p - log_m))

        # KL(q || m) iterated over q's support
        log_p = np.array([p.log_likelihood(ng) for ng in self.unique_ngrams()])
        log_q = np.array([self.log_likelihood(ng) for ng in self.unique_ngrams()])
        log_m = np.logaddexp(log_p - np.log(2), log_q - np.log(2))
        kl_q_m = np.sum(np.exp(log_q) * (log_q - log_m))

        return 0.5 * (kl_p_m + kl_q_m) / np.log(2)

# =============================================================================
# 03. Vocab-Based Tokenizer And Dataset
# =============================================================================
class CharTokenizer:
    def __init__(self, vocab_file, add_bos_and_eos=True, padding_side='right',
                 bos_token=None, eos_token=None, sep_token=None, unk_token=None, pad_token=None):
        self.add_bos_and_eos = add_bos_and_eos
        self.padding_side = padding_side
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.sep_token = sep_token
        self.unk_token = unk_token
        self.pad_token = pad_token
        with open(vocab_file, encoding="utf-8") as f:
            self.encoder = json.load(f)
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bos_token_id = self.encoder[self.bos_token]
        self.eos_token_id = self.encoder[self.eos_token]
        self.sep_token_id = self.encoder[self.sep_token]
        self.pad_token_id = self.encoder[self.pad_token]
        self.unk_token_id = self.encoder[self.unk_token]

    @property
    def vocab_size(self):
        return len(self.encoder)

    def _tokenize(self, text: str):
        return list(text.strip())

    def encode(self, text: str, return_is_tensor=False):
        ids = [self.encoder.get(c, self.unk_token_id) for c in self._tokenize(text)]
        if self.add_bos_and_eos:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        return torch.tensor(ids) if return_is_tensor else ids

    def decode(self, indices):
        chars = []
        for idx in indices:
            idx = int(idx)
            if idx in [self.bos_token_id, self.eos_token_id, self.pad_token_id]:
                continue
            elif idx == self.sep_token_id:
                ch = ' '
            else:
                ch = self.decoder[idx]
            chars.append(ch)
        return "".join(chars)

class PasswordDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=14):
        self.data = [line.rstrip("\n") for line in open(file_path, encoding="utf-8", errors="ignore") if line.strip()]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ids = self.tokenizer.encode(self.data[idx])
        if len(ids) < self.max_length:
            pad_len = self.max_length - len(ids)
            if self.tokenizer.padding_side == "right":
                ids += [self.tokenizer.pad_token_id] * pad_len
            else:
                ids = [self.tokenizer.pad_token_id] * pad_len + ids
        else:
            ids = ids[:self.max_length]
        return torch.tensor(ids, dtype=torch.long)

# =============================================================================
# 04. PassGAN Building Blocks
# =============================================================================
class Conv1D(nn.Module):
    def __init__(self, name, input_dim, output_dim, filter_size, inputs=None):
        super().__init__()
        self.conv = nn.Conv1d(input_dim, output_dim, filter_size, padding=filter_size//2)
        self.name = name
    
    def forward(self, x):
        return self.conv(x)

class Linear(nn.Module):
    def __init__(self, name, input_dim, output_dim, inputs=None):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.name = name
    
    def forward(self, x):
        return self.linear(x)

class ResBlock(nn.Module):
    def __init__(self, name, dim):
        super().__init__()
        self.name = name
        self.conv1 = Conv1D(name + '.1', dim, dim, 5)
        self.conv2 = Conv1D(name + '.2', dim, dim, 5)
    
    def forward(self, inputs):
        output = inputs
        output = F.relu(output)
        output = self.conv1(output)
        output = F.relu(output)
        output = self.conv2(output)
        return inputs + (0.3 * output)

class Generator(nn.Module):
    def __init__(self, seq_len, layer_dim, output_dim):
        super().__init__()
        self.seq_len = seq_len
        self.layer_dim = layer_dim
        self.output_dim = output_dim
        
        # Generator.Input: 128 -> seq_len * layer_dim
        self.input_linear = Linear('Generator.Input', 128, seq_len * layer_dim)
        
        # 5個ResBlock
        self.resblock1 = ResBlock('Generator.1', layer_dim)
        self.resblock2 = ResBlock('Generator.2', layer_dim)
        self.resblock3 = ResBlock('Generator.3', layer_dim)
        self.resblock4 = ResBlock('Generator.4', layer_dim)
        self.resblock5 = ResBlock('Generator.5', layer_dim)
        
        # Generator.Output: layer_dim -> output_dim
        self.output_conv = Conv1D('Generator.Output', layer_dim, output_dim, 1)
    
    def forward(self, n_samples):
        # make_noise(shape=[n_samples, 128])
        noise = torch.randn(n_samples, 128, device=next(self.parameters()).device)
        
        # Linear transformation
        output = self.input_linear(noise)
        
        # Reshape to [-1, layer_dim, seq_len]
        output = output.reshape(-1, self.layer_dim, self.seq_len)
        
        # 5個ResBlock
        output = self.resblock1(output)
        output = self.resblock2(output)
        output = self.resblock3(output)
        output = self.resblock4(output)
        output = self.resblock5(output)
        
        # Output convolution
        output = self.output_conv(output)
        
        # Transpose [0, 2, 1] -> [batch, seq_len, vocab_size]
        output = output.transpose(1, 2)
        
        # Softmax
        output = self.softmax(output, self.output_dim)
        
        return output
    
    def softmax(self, logits, num_classes):
        # 對應原始的softmax函數
        original_shape = logits.shape
        reshaped = logits.reshape(-1, num_classes)
        softmaxed = F.softmax(reshaped, dim=-1)
        return softmaxed.reshape(original_shape)

class Discriminator(nn.Module):
    def __init__(self, seq_len, layer_dim, input_dim):
        super().__init__()
        self.seq_len = seq_len
        self.layer_dim = layer_dim
        self.input_dim = input_dim
        
        # Discriminator.Input: input_dim -> layer_dim
        self.input_conv = Conv1D('Discriminator.Input', input_dim, layer_dim, 1)
        
        # 5個ResBlock
        self.resblock1 = ResBlock('Discriminator.1', layer_dim)
        self.resblock2 = ResBlock('Discriminator.2', layer_dim)
        self.resblock3 = ResBlock('Discriminator.3', layer_dim)
        self.resblock4 = ResBlock('Discriminator.4', layer_dim)
        self.resblock5 = ResBlock('Discriminator.5', layer_dim)
        
        # Discriminator.Output: seq_len * layer_dim -> 1
        self.output_linear = Linear('Discriminator.Output', seq_len * layer_dim, 1)
    
    def forward(self, inputs):
        # inputs shape: [batch, seq_len, input_dim]
        # Transpose [0, 2, 1] -> [batch, input_dim, seq_len]
        output = inputs.transpose(1, 2)
        
        # Input convolution
        output = self.input_conv(output)
        
        # 5個ResBlock
        output = self.resblock1(output)
        output = self.resblock2(output)
        output = self.resblock3(output)
        output = self.resblock4(output)
        output = self.resblock5(output)
        
        # Reshape to [batch, seq_len * layer_dim]
        output = output.reshape(-1, self.seq_len * self.layer_dim)
        
        # Output linear
        output = self.output_linear(output)
        
        return output

# =============================================================================
# 05. WGAN-GP PassGAN Model
# =============================================================================
class PassGANModel:
    def __init__(self, vocab_size, seq_length, device='cpu', layer_dim=128, 
                 critic_iters=10, lambda_gp=10):
        self.vocab_size = vocab_size
        self.seq_length = seq_length
        self.device = device
        self.layer_dim = layer_dim
        self.critic_iters = critic_iters
        self.lambda_gp = lambda_gp
        
        self.generator = Generator(
            seq_len=seq_length,
            layer_dim=layer_dim,
            output_dim=vocab_size
        ).to(device)
        
        self.discriminator = Discriminator(
            seq_len=seq_length,
            layer_dim=layer_dim,
            input_dim=vocab_size
        ).to(device)
        
        # 對應原始PassGAN的優化器設定
        self.g_optimizer = optim.Adam(self.generator.parameters(), 
                                     lr=1e-4, betas=(0.5, 0.9))
        self.d_optimizer = optim.Adam(self.discriminator.parameters(), 
                                     lr=1e-4, betas=(0.5, 0.9))
    
    def gradient_penalty(self, real_data, fake_data, batch_size):
        """WGAN-GP梯度懲罰"""
        alpha = torch.rand(batch_size, 1, 1, device=self.device)
        interpolates = alpha * real_data + (1 - alpha) * fake_data
        interpolates.requires_grad_(True)
        
        d_interpolates = self.discriminator(interpolates)
        
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(d_interpolates),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        gradients = gradients.reshape(batch_size, -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        
        return gradient_penalty
    
    def train_step(self, real_data):
        """對應原始PassGAN的訓練步驟"""
        batch_size = real_data.size(0)
        
        # 轉換為one-hot
        real_data_onehot = F.one_hot(real_data, self.vocab_size).float()
        
        # 訓練判別器（對應critic_iters次）
        for _ in range(self.critic_iters):
            self.d_optimizer.zero_grad()
            
            # 真實數據得分
            d_real = self.discriminator(real_data_onehot)
            
            # 假數據得分
            fake_data_probs = self.generator(batch_size)
            d_fake = self.discriminator(fake_data_probs.detach())
            
            # WGAN損失：max(D(real)) - max(D(fake))
            d_loss = torch.mean(d_fake) - torch.mean(d_real)
            
            # 梯度懲罰
            gp = self.gradient_penalty(real_data_onehot, fake_data_probs.detach(), batch_size)
            d_loss_total = d_loss + self.lambda_gp * gp
            
            d_loss_total.backward()
            self.d_optimizer.step()
        
        # 訓練生成器
        self.g_optimizer.zero_grad()
        
        fake_data_probs = self.generator(batch_size)
        g_fake_score = self.discriminator(fake_data_probs)
        
        # 生成器損失：max(D(fake))
        g_loss = -torch.mean(g_fake_score)
        
        g_loss.backward()
        self.g_optimizer.step()
        
        return d_loss.item(), g_loss.item()
    
    def generate_samples(self, num_samples=64):
        """生成樣本（對應原始的generate_samples函數）"""
        self.generator.eval()
        with torch.no_grad():
            fake_probs = self.generator(num_samples)
            # 使用argmax而不是采樣，對應原始代碼
            fake_data = torch.argmax(fake_probs, dim=-1)
        self.generator.train()
        return fake_data.cpu().numpy()
    
    def generate_batch(self, batch_size=1000):
        """批量生成密碼（用於FHR/UHR計算）"""
        self.generator.eval()
        with torch.no_grad():
            fake_probs = self.generator(batch_size)
            # 從機率分布中採樣
            fake_data = torch.multinomial(fake_probs.reshape(-1, self.vocab_size), 1)
            fake_data = fake_data.reshape(batch_size, fake_probs.size(1))
        self.generator.train()
        return fake_data.cpu().numpy()

# =============================================================================
# 06. Original PassGAN CLI Mode
# =============================================================================
def parse_args(argv=None):
    """對應原始PassGAN的參數解析"""
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--training-data', '-i',
                        default=TRAIN_FILE,
                        dest='training_data',
                        help='Path to training data file (default: processed_data/rockyou_train.txt)')
    
    parser.add_argument('--output-dir', '-o',
                        default='original_passgan_output',
                        dest='output_dir',
                        help='Output directory (default: original_passgan_output).')
    
    parser.add_argument('--save-every', '-s',
                        type=int,
                        default=5000,
                        dest='save_every',
                        help='Save model checkpoints after this many iterations (default: 5000)')
    
    parser.add_argument('--iters', '-n',
                        type=int,
                        default=200000,
                        dest='iters',
                        help='The number of training iterations (default: 200000)')
    
    parser.add_argument('--batch-size', '-b',
                        type=int,
                        default=64,
                        dest='batch_size',
                        help='Batch size (default: 64).')
    
    parser.add_argument('--seq-length', '-l',
                        type=int,
                        default=10,
                        dest='seq_length',
                        help='The maximum password length (default: 10)')
    
    parser.add_argument('--layer-dim', '-d',
                        type=int,
                        default=128,
                        dest='layer_dim',
                        help='The hidden layer dimensionality for the generator and discriminator (default: 128)')
    
    parser.add_argument('--critic-iters', '-c',
                        type=int,
                        default=10,
                        dest='critic_iters',
                        help='The number of discriminator weight updates per generator update (default: 10)')
    
    parser.add_argument('--lambda-gp', '-p',
                        type=int,
                        default=10,
                        dest='lambda_gp',
                        help='The gradient penalty lambda hyperparameter (default: 10)')
    
    return parser.parse_args(argv)


def passgan_args_to_dict(args):
    return {
        'training_data': args.training_data,
        'output_dir': args.output_dir,
        'save_every': args.save_every,
        'iters': args.iters,
        'batch_size': args.batch_size,
        'seq_length': args.seq_length,
        'layer_dim': args.layer_dim,
        'critic_iters': args.critic_iters,
        'lambda_gp': args.lambda_gp
    }

def train_original_passgan(args=None):
    """對應原始PassGAN的完整訓練流程"""
    if args is None:
        args = parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f" 使用設備: {device}")
    
    # 載入數據集（對應原始的utils.load_dataset）
    lines, charmap, inv_charmap = load_dataset(
        path=args.training_data,
        max_length=args.seq_length
    )
    
    print(f"Loaded {len(lines)} training samples")
    print(f"Vocabulary size: {len(charmap)}")
    print(f"Sequence length: {args.seq_length}")
    
    # 建立輸出目錄
    if not os.path.isdir(args.output_dir):
        os.makedirs(args.output_dir)
    if not os.path.isdir(os.path.join(args.output_dir, 'checkpoints')):
        os.makedirs(os.path.join(args.output_dir, 'checkpoints'))
    if not os.path.isdir(os.path.join(args.output_dir, 'samples')):
        os.makedirs(os.path.join(args.output_dir, 'samples'))
    
    # 保存字符映射（對應原始代碼）
    with open(os.path.join(args.output_dir, 'charmap.pickle'), 'wb') as f:
        pickle.dump(charmap, f)
    with open(os.path.join(args.output_dir, 'inv_charmap.pickle'), 'wb') as f:
        pickle.dump(inv_charmap, f)
    
    # 建立模型
    model = PassGANModel(
        vocab_size=len(charmap),
        seq_length=args.seq_length,
        device=device,
        layer_dim=args.layer_dim,
        critic_iters=args.critic_iters,
        lambda_gp=args.lambda_gp
    )
    
    # lines 是字元 tuple list，直接傳給 NgramLanguageModel（字元型別正確）
    # 原版在訓練前先用前 10*batch_size 筆做 validation JSD 基準
    validation_char_ngram_lms = [NgramLanguageModel(i+1, lines[:10*args.batch_size]) for i in range(4)]
    true_char_ngram_lms = [NgramLanguageModel(i+1, lines[10*args.batch_size:]) for i in range(4)]
    for i in range(4):
        print(f"validation JSD n={i+1}: {true_char_ngram_lms[i].js_with(validation_char_ngram_lms[i]):.4f}")
    true_char_ngram_lms = [NgramLanguageModel(i+1, lines) for i in range(4)]

    # 數據生成器：char tuple → int tensor（對應原始 inf_train_gen）
    def inf_train_gen():
        while True:
            np.random.shuffle(lines)
            for i in range(0, len(lines) - args.batch_size + 1, args.batch_size):
                batch = lines[i:i + args.batch_size]
                yield torch.tensor(
                    [[charmap[c] for c in l] for l in batch],
                    dtype=torch.long, device=device
                )

    gen = inf_train_gen()

    # 生成樣本並解碼為字元 tuple（對應原始 generate_samples）
    def generate_samples_chars(n_batches=10):
        model.generator.eval()
        decoded = []
        with torch.no_grad():
            for _ in range(n_batches):
                fake_probs = model.generator(args.batch_size)
                fake_indices = torch.argmax(fake_probs, dim=-1).cpu().numpy()
                for seq in fake_indices:
                    decoded.append(tuple(inv_charmap.get(int(idx), 'unk') for idx in seq))
        model.generator.train()
        return decoded

    # Training loop
    print(f"Start training for {args.iters} iterations")

    d_loss = g_loss = 0.0

    for iteration in range(args.iters):
        start_time = time.time()

        # 原始 PassGAN 訓練順序：Generator 先（iteration 0 跳過），再 Discriminator critic_iters 次
        if iteration > 0:
            model.g_optimizer.zero_grad()
            fake_probs = model.generator(args.batch_size)
            g_score = model.discriminator(fake_probs)
            g_loss = -torch.mean(g_score)
            g_loss.backward()
            model.g_optimizer.step()
            g_loss = g_loss.item()

        for _ in range(args.critic_iters):
            real_data = next(gen)
            real_onehot = F.one_hot(real_data, len(charmap)).float()
            model.d_optimizer.zero_grad()
            d_real = model.discriminator(real_onehot)
            fake_probs = model.generator(args.batch_size)
            d_fake = model.discriminator(fake_probs.detach())
            d_loss = torch.mean(d_fake) - torch.mean(d_real)
            gp = model.gradient_penalty(real_onehot, fake_probs.detach(), args.batch_size)
            (d_loss + args.lambda_gp * gp).backward()
            model.d_optimizer.step()
            d_loss = d_loss.item()

        iteration_time = time.time() - start_time

        # 每100次迭代評估和記錄
        if iteration % 100 == 0 and iteration > 0:
            # 生成字元 tuple 樣本，與 true_char_ngram_lms 型別一致
            samples = generate_samples_chars(n_batches=10)

            js_scores = []
            for i in range(4):
                lm = NgramLanguageModel(i+1, samples)
                js_scores.append(lm.js_with(true_char_ngram_lms[i]))

            print(f"Iter {iteration}: D_loss={d_loss:.4f}, G_loss={g_loss:.4f}, "
                  f"Time={iteration_time:.3f}s, JS=[{', '.join([f'{js:.4f}' for js in js_scores])}]")

            with open(os.path.join(args.output_dir, 'samples', f'samples_{iteration}.txt'), 'w') as f:
                for s in samples:
                    f.write(''.join(s) + '\n')
        
        # 保存模型檢查點
        if iteration % args.save_every == 0 and iteration > 0:
            checkpoint = {
                'iteration': iteration,
                'generator_state_dict': model.generator.state_dict(),
                'discriminator_state_dict': model.discriminator.state_dict(),
                'charmap': charmap,
                'inv_charmap': inv_charmap,
                'args': passgan_args_to_dict(args)
            }
            torch.save(checkpoint, 
                      os.path.join(args.output_dir, 'checkpoints', f'checkpoint_{iteration}.pth'))
            print(f" 已保存檢查點: checkpoint_{iteration}.pth")
    
    final_checkpoint = {
        'iteration': args.iters,
        'generator_state_dict': model.generator.state_dict(),
        'discriminator_state_dict': model.discriminator.state_dict(),
        'charmap': charmap,
        'inv_charmap': inv_charmap,
        'args': passgan_args_to_dict(args)
    }
    torch.save(
        final_checkpoint,
        os.path.join(args.output_dir, 'checkpoints', f'checkpoint_{args.iters}.pth')
    )
    print(f" 已保存最終檢查點: checkpoint_{args.iters}.pth")

    print(" 訓練完成!")
    return model, charmap, inv_charmap

# =============================================================================
# 07. Vocab-Based PassGAN Training Mode
# =============================================================================
def train_passgan(
    train_file_path,
    vocab_file,
    output_dir="passgan_output",
    iters=200000,  # 改為迭代次數，對應原始設定
    batch_size=64,
    max_length=14,
    save_every=5000,  # 對應原始設定
    layer_dim=128
):
    """簡化版訓練函數（兼容之前的接口，但使用原始迭代模式）"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f" 使用設備: {device}")
    
    # 建立tokenizer和數據集 - 使用統一的參數
    tokenizer = CharTokenizer(
        vocab_file=vocab_file,
        add_bos_and_eos=True,
        padding_side='right',
        bos_token='<BOS>',
        eos_token='<EOS>',
        sep_token='<SEP>',
        unk_token='<UNK>',
        pad_token='<PAD>'
    )
    
    # 設置max_length屬性給tokenizer，以便模型使用
    tokenizer.max_length = max_length
    
    dataset = PasswordDataset(train_file_path, tokenizer, max_length)
    
    print(f" 詞彙表大小: {tokenizer.vocab_size}")
    print(f" 訓練數據: {len(dataset)} 個密碼")
    print(f" 最大長度: {max_length}")
    print(f" 訓練迭代: {iters} 次（對應原始PassGAN設定）")
    
    # 建立模型（使用WGAN-GP）
    model = PassGANModel(
        vocab_size=tokenizer.vocab_size,
        seq_length=max_length,
        device=device,
        layer_dim=layer_dim,
        critic_iters=5,  # 稍微減少以提高訓練速度
        lambda_gp=10
    )
    
    # 建立輸出目錄
    os.makedirs(output_dir, exist_ok=True)
    
    # 數據生成器（對應原始的inf_train_gen）
    def inf_train_gen():
        while True:
            indices = list(range(len(dataset)))
            np.random.shuffle(indices)
            for i in range(0, len(indices) - batch_size + 1, batch_size):
                batch_indices = indices[i:i + batch_size]
                batch_data = [dataset[idx] for idx in batch_indices]
                yield torch.stack(batch_data).to(device)
    
    gen = inf_train_gen()
    
    # 訓練循環（對應原始PassGAN）
    print(f" 開始訓練 - 總共 {iters} 次迭代")
    
    for iteration in range(iters):
        start_time = time.time()
        
        # 獲取批次數據
        batch = next(gen)
        
        # 訓練步驟
        d_loss, g_loss = model.train_step(batch)
        
        # 記錄訓練時間
        iteration_time = time.time() - start_time
        
        # 每100次迭代顯示進度
        if iteration % 100 == 0:
            print(f"Iter {iteration}/{iters}: D_loss={d_loss:.4f}, G_loss={g_loss:.4f}, Time={iteration_time:.3f}s")
        
        # 每1000次迭代生成樣本檢查
        if iteration % 1000 == 0 and iteration > 0:
            sample_indices = model.generate_samples(5)
            sample_passwords = []
            for sample in sample_indices:
                password = tokenizer.decode(sample)
                sample_passwords.append(password)
            print(f" 樣本密碼 (Iter {iteration}): {sample_passwords}")
        
        # 保存模型檢查點（對應原始設定）
        if iteration % save_every == 0 and iteration > 0:
            checkpoint = {
                'iteration': iteration,
                'generator_state_dict': model.generator.state_dict(),
                'discriminator_state_dict': model.discriminator.state_dict(),
                'tokenizer_vocab': tokenizer.encoder,
                'tokenizer_config': {
                    'add_bos_and_eos': tokenizer.add_bos_and_eos,
                    'padding_side': tokenizer.padding_side,
                    'bos_token': tokenizer.bos_token,
                    'eos_token': tokenizer.eos_token,
                    'sep_token': tokenizer.sep_token,
                    'unk_token': tokenizer.unk_token,
                    'pad_token': tokenizer.pad_token,
                    'max_length': max_length
                },
                'layer_dim': layer_dim,
                'max_length': max_length,
                'vocab_size': tokenizer.vocab_size
            }
            torch.save(checkpoint, os.path.join(output_dir, f'passgan_iter_{iteration}.pth'))
            print(f" 已保存模型: passgan_iter_{iteration}.pth")
    
    # 保存最終模型
    final_checkpoint = {
        'iteration': iters,
        'generator_state_dict': model.generator.state_dict(),
        'discriminator_state_dict': model.discriminator.state_dict(),
        'tokenizer_vocab': tokenizer.encoder,
        'tokenizer_config': {
            'add_bos_and_eos': tokenizer.add_bos_and_eos,
            'padding_side': tokenizer.padding_side,
            'bos_token': tokenizer.bos_token,
            'eos_token': tokenizer.eos_token,
            'sep_token': tokenizer.sep_token,
            'unk_token': tokenizer.unk_token,
            'pad_token': tokenizer.pad_token,
            'max_length': max_length
        },
        'layer_dim': layer_dim,
        'max_length': max_length,
        'vocab_size': tokenizer.vocab_size
    }
    torch.save(final_checkpoint, os.path.join(output_dir, 'passgan_final.pth'))
    print(f" 已保存最終模型: passgan_final.pth")
    
    return model, tokenizer
          
    
    

# =============================================================================
# 08. Evaluation Utilities
# =============================================================================
def load_test_passwords(filepath):
    with open(filepath, "r", encoding="utf-8", errors='ignore') as f:
        return [line.strip() for line in f if line.strip()]

def load_passgan_model(model_path, device='cpu'):
    """Load either the original charmap checkpoint or the vocab.json checkpoint."""
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location=device)
    
    if 'charmap' in checkpoint:
        # Original PassGAN checkpoint: dynamic charmap saved in the checkpoint.
        charmap = checkpoint['charmap']
        inv_charmap = checkpoint['inv_charmap']
        args = checkpoint.get('args')
        
        vocab_size = len(charmap)
        if isinstance(args, dict):
            seq_length = args.get('seq_length', 10)
            layer_dim = args.get('layer_dim', 128)
        else:
            seq_length = args.seq_length if args else 10
            layer_dim = args.layer_dim if args else 128
        
        model = PassGANModel(
            vocab_size=vocab_size,
            seq_length=seq_length,
            device=device,
            layer_dim=layer_dim
        )
        model.generator.load_state_dict(checkpoint['generator_state_dict'])
        model.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        
        return model, charmap, inv_charmap
    
    else:
        # Vocab.json checkpoint: tokenizer vocabulary is saved with the model.
        class DummyTokenizer:
            pass
        
        tokenizer = DummyTokenizer()
        tokenizer.encoder = checkpoint['tokenizer_vocab']
        tokenizer.decoder = {v: k for k, v in tokenizer.encoder.items()}
        
        config = checkpoint['tokenizer_config']
        tokenizer.add_bos_and_eos = config['add_bos_and_eos']
        tokenizer.padding_side = config['padding_side']
        tokenizer.bos_token = config['bos_token']
        tokenizer.eos_token = config['eos_token']
        tokenizer.sep_token = config['sep_token']
        tokenizer.unk_token = config['unk_token']
        tokenizer.pad_token = config['pad_token']
        tokenizer.max_length = config['max_length']
        
        tokenizer.bos_token_id = tokenizer.encoder[tokenizer.bos_token]
        tokenizer.eos_token_id = tokenizer.encoder[tokenizer.eos_token]
        tokenizer.sep_token_id = tokenizer.encoder[tokenizer.sep_token]
        tokenizer.pad_token_id = tokenizer.encoder[tokenizer.pad_token]
        tokenizer.unk_token_id = tokenizer.encoder[tokenizer.unk_token]
        tokenizer.vocab_size = len(tokenizer.encoder)
        
        # Rebuild decode behavior without requiring the original tokenizer object.
        def decode_method(self, indices):
            chars = []
            for idx in indices:
                idx = int(idx)
                if idx in [self.bos_token_id, self.eos_token_id, self.pad_token_id]:
                    continue
                elif idx == self.sep_token_id:
                    ch = ' '
                else:
                    ch = self.decoder.get(idx, '<UNK>')
                chars.append(ch)
            return "".join(chars)
        
        tokenizer.decode = decode_method.__get__(tokenizer, DummyTokenizer)
        
        # Rebuild model with the checkpoint dimensions.
        layer_dim = checkpoint.get('layer_dim', 128)
        max_length = checkpoint.get('max_length', 14)
        vocab_size = checkpoint.get('vocab_size', tokenizer.vocab_size)
        
        model = PassGANModel(
            vocab_size=vocab_size,
            seq_length=max_length,
            device=device,
            layer_dim=layer_dim
        )
        model.generator.load_state_dict(checkpoint['generator_state_dict'])
        model.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        
        return model, tokenizer


def generate_and_calculate_fhr_uhr(
    model_path,
    test_path,
    output_path="passgan_result.csv",
    sample_sizes=[10, 100, 1000, 10000, 100000, 1000000],
    batch_size=1000
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model checkpoint.
    model_data = load_passgan_model(model_path, device)
    if len(model_data) == 3:
        # Original PassGAN checkpoint: charmap-based decoding.
        model, charmap, inv_charmap = model_data
        def decode_password(indices):
            chars = []
            for idx in indices:
                ch = inv_charmap.get(int(idx), '')
                if ch in ['`', 'unk']:
                    continue
                chars.append(ch)
            return ''.join(chars)
    else:
        # Vocab-based checkpoint: tokenizer-based decoding.
        model, tokenizer = model_data
        def decode_password(indices):
            return tokenizer.decode(indices)
    
    # Load test set. Metrics are aligned with DS-VAE evaluation.
    test_passwords = load_test_passwords(test_path)
    test_counter = pd.Series(test_passwords).value_counts().to_dict()
    test_set = set(test_passwords)
    total_test_passwords = len(test_passwords)
    total_unique_test_passwords = len(test_set)
    print(f"Loaded test set: {total_test_passwords:,} total / {total_unique_test_passwords:,} unique")

    # Result rows written to CSV.
    results = []

    for sample_size in sample_sizes:
        print(f"\nGenerating {sample_size:,} guesses...")
        start_time = time.time()

        generated_passwords = []
        guess_count = 0

        with tqdm(total=sample_size, desc=f"Generating {sample_size}") as pbar:
            while guess_count < sample_size:
                current_batch_size = min(batch_size, sample_size - guess_count)
                batch_indices = model.generate_batch(current_batch_size)

                for sample_indices in batch_indices:
                    if guess_count >= sample_size:
                        break
                    password = decode_password(sample_indices)
                    generated_passwords.append(password)
                    guess_count += 1
                    pbar.update(1)

        # FHR/UHR definitions are aligned with DS-VAE:
        # FHR = sum(freq_T(p) for p in unique_generated if p in T) / |T|
        # UHR = |unique_generated intersect T_unique| / |T_unique|
        total_generated = len(generated_passwords)
        unique_passwords = set(generated_passwords)
        unique_count = len(unique_passwords)
        duplicate_count = total_generated - unique_count

        unique_hits = len(unique_passwords & test_set)
        fhr_hits = sum(test_counter.get(pw, 0) for pw in unique_passwords)

        fhr = fhr_hits / total_test_passwords if total_test_passwords > 0 else 0
        uhr = unique_hits / total_unique_test_passwords if total_unique_test_passwords > 0 else 0
        uniqueness_ratio = unique_count / total_generated if total_generated > 0 else 0

        generation_time = time.time() - start_time

        results.append({
            "sample_size": sample_size,
            "total_generated": total_generated,
            "unique_count": unique_count,
            "duplicate_count": duplicate_count,
            "unique_hits": unique_hits,
            "fhr_hits": fhr_hits,
            "fhr": fhr,
            "uhr": uhr,
            "uniqueness_ratio": uniqueness_ratio,
            "generation_time": generation_time
        })

        print(
            f"Finished {sample_size:,} guesses | "
            f"FHR={fhr:.6f} | UHR={uhr:.6f} | "
            f"Uniqueness={uniqueness_ratio:.4f} | Time={generation_time:.2f}s"
        )

    # Save CSV.
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")

    return df


# =============================================================================
# 09. Script Entry Point
# =============================================================================
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "original":
        # Original PassGAN mode: builds a charmap from training data.
        print("Running original PassGAN mode: dynamic charmap, max_length=10")
        
        # Default arguments for the original PassGAN workflow.
        class Args:
            training_data = TRAIN_FILE
            output_dir = "original_passgan_output"
            save_every = 5000
            iters = 200000
            batch_size = 64
            seq_length = 10
            layer_dim = 128
            critic_iters = 10
            lambda_gp = 10
        
        args = Args()
        
        # Extra CLI arguments can override the defaults above.
        if len(sys.argv) > 2:
            try:
                args = parse_args(sys.argv[2:])
            except Exception:
                print("Using default original PassGAN arguments.")
        
        model, charmap, inv_charmap = train_original_passgan(args)
        
        print("Original PassGAN training complete.")
        print("To evaluate the checkpoint, run:")
        print(f"python {sys.argv[0]} evaluate {args.output_dir}/checkpoints/checkpoint_{args.iters}.pth")
        
    elif len(sys.argv) > 1 and sys.argv[1] == "evaluate":
        # Evaluation mode: supports both original and vocab-based checkpoints.
        if len(sys.argv) < 3:
            print("Please provide a model path.")
            print("Usage: python script.py evaluate <model_path>")
            sys.exit(1)
        
        model_path = sys.argv[2]
        test_path = TEST_FILE
        
        print(f"Evaluating model: {model_path}")
        generate_and_calculate_fhr_uhr(
            model_path=model_path,
            test_path=test_path,
            output_path="passgan_evaluation_result.csv",
            sample_sizes=[10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000]
        )

    else:
        # Vocab-based mode: uses processed_data/vocab.json and max_length=14.
        print("Running vocab-based PassGAN mode: processed_data/vocab.json, max_length=14")
        model, tokenizer = train_passgan(
            train_file_path=TRAIN_FILE,
            vocab_file=VOCAB_FILE,
            output_dir="passgan_output",
            iters=195000,
            batch_size=64,
            max_length=14,
            save_every=5000,
            layer_dim=128
        )
        
        print("PassGAN training complete.")
        print("To evaluate the checkpoint, run:")
        print(f"python {sys.argv[0]} evaluate passgan_output/passgan_final.pth")
        
    print("\nUsage:")
    print("  python script.py                    # vocab-based mode: vocab.json + max_length=14")
    print("  python script.py original           # original mode: dynamic charmap + max_length=10")
    print("  python script.py evaluate <model>   # evaluate with DS-VAE-aligned FHR/UHR")

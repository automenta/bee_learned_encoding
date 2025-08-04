import torch
import requests
import os
import re
from collections import Counter, OrderedDict

class Vocab:
    def __init__(self, counter, max_size=10000, specials=['<unk>']):
        self.specials = specials
        self.word2idx = {word: i for i, word in enumerate(specials)}
        for i, (word, _) in enumerate(counter.most_common(max_size - len(specials))):
            self.word2idx[word] = i + len(specials)
        self.unk_idx = self.word2idx['<unk>']
        self.idx2word = {i: w for w, i in self.word2idx.items()}

    def __len__(self):
        return len(self.word2idx)

    def __call__(self, tokens):
        return [self.word2idx.get(token, self.unk_idx) for token in tokens]

def basic_english_tokenizer(line):
    line = re.sub(r'[^a-zA-Z0-9\s]', ' ', line)
    return line.lower().split()

def download_file(url, filename):
    """Download a file if it doesn't exist."""
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(response.text)
        except requests.exceptions.RequestException as e:
            print(f"Failed to download {url}: {e}")
            raise

def read_data(filename, tokenizer):
    """Read data from a file and tokenize it."""
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            yield tokenizer(line)

def get_data_tensor(filepath, vocab, tokenizer):
    """Tokenizes and numericalizes the dataset into a single tensor."""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip() == '':
                continue
            data.extend(vocab(tokenizer(line)))
    return torch.tensor(data, dtype=torch.long)

def batchify(data: torch.Tensor, bsz: int, device: str):
    """
    Arranges the data into bsz separate sequences, removing extra elements.
    """
    seq_len = data.size(0) // bsz
    data = data[:seq_len * bsz]
    data = data.view(bsz, seq_len).t().contiguous()
    return data.to(device)

def get_processed_data(batch_size: int, device: str, vocab_size: int = 10000):
    """
    Downloads, processes, and batches the PennTreebank dataset from raw text files.
    """
    base_url = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/"
    train_file, val_file, test_file = "ptb.train.txt", "ptb.valid.txt", "ptb.test.txt"

    os.makedirs("data", exist_ok=True)

    train_path = os.path.join("data", train_file)
    val_path = os.path.join("data", val_file)
    test_path = os.path.join("data", test_file)

    print("Fetching Penn Treebank dataset...")
    download_file(base_url + train_file, train_path)
    download_file(base_url + val_file, val_path)
    download_file(base_url + test_file, test_path)

    tokenizer = basic_english_tokenizer

    print("Building vocabulary...")
    counter = Counter()
    for tokens in read_data(train_path, tokenizer):
        counter.update(tokens)
    vocab = Vocab(counter, max_size=vocab_size)

    train_data = get_data_tensor(train_path, vocab, tokenizer)
    val_data = get_data_tensor(val_path, vocab, tokenizer)
    test_data = get_data_tensor(test_path, vocab, tokenizer)

    train_data = batchify(train_data, batch_size, device)
    val_data = batchify(val_data, batch_size, device)
    test_data = batchify(test_data, batch_size, device)

    return train_data, val_data, test_data, vocab

def get_batch(source: torch.Tensor, i: int, bptt: int):
    """
    Args:
        source: Tensor, shape [full_seq_len, batch_size]
        i: int, index
    Returns:
        tuple (data, target)
    """
    seq_len = min(bptt, len(source) - 1 - i)
    data = source[i:i+seq_len]
    target = source[i+1:i+1+seq_len].reshape(-1)
    return data, target

if __name__ == '__main__':
    device = "cpu"
    bptt = 35
    train_data, _, _, vocab = get_processed_data(batch_size=20, device=device, vocab_size=1000)
    print(f"Vocab size: {len(vocab)}")
    print(f"Train data shape: {train_data.shape}")

    data, targets = get_batch(train_data, 0, bptt)
    print(f"First batch data shape: {data.shape}")
    print(f"First batch target shape: {targets.shape}")

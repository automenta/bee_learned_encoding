import torch
import requests
import os
import re
from collections import Counter
from torch.utils.data import DataLoader
from datasets import load_dataset
import torch.nn as nn

# --- Custom Vocab and Tokenizer ---

class Vocab:
    """A custom vocabulary class."""
    def __init__(self, counter, max_size=25000, specials=['<unk>', '<pad>']):
        self.specials = specials
        self.pad_idx = specials.index('<pad>') if '<pad>' in specials else 1
        self.unk_idx = specials.index('<unk>') if '<unk>' in specials else 0

        self.word2idx = {word: i for i, word in enumerate(specials)}
        for i, (word, _) in enumerate(counter.most_common(max_size - len(specials))):
            self.word2idx[word] = i + len(specials)

        self.idx2word = {i: w for w, i in self.word2idx.items()}

    def __len__(self):
        return len(self.word2idx)

    def __call__(self, tokens):
        return [self.word2idx.get(token, self.unk_idx) for token in tokens]

def basic_english_tokenizer(line):
    """A simple tokenizer that mirrors torchtext's basic_english."""
    line = re.sub(r'[^a-zA-Z0-9\s]', ' ', line)
    return line.lower().split()

# --- Data Fetching and Processing Utilities ---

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

# --- Task-Specific Data Loaders ---

def get_classification_data(dataset_name, batch_size, device, vocab_size=25000, max_len=256):
    """
    Downloads, processes, and batches a classification dataset (IMDB or AG_NEWS)
    using Hugging Face datasets and our custom Vocab/tokenizer.
    """
    tokenizer = basic_english_tokenizer

    if dataset_name.lower() == 'imdb':
        dataset = load_dataset('imdb')
        num_classes = 2
        text_field = 'text'
        label_field = 'label'
    elif dataset_name.lower() == 'ag_news':
        dataset = load_dataset('ag_news')
        num_classes = 4
        text_field = 'text'
        label_field = 'label'
    else:
        raise ValueError("Unsupported dataset: please choose 'imdb' or 'ag_news'")

    # Split the original training set
    train_val_split = dataset['train'].train_test_split(test_size=0.2, seed=42, stratify_by_column=label_field)
    train_dataset = train_val_split['train']
    val_dataset = train_val_split['test']
    test_dataset = dataset['test']

    # Build vocabulary from the training set
    print("Building vocabulary from training data...")
    counter = Counter()
    for example in train_dataset:
        counter.update(tokenizer(example[text_field]))
    vocab = Vocab(counter, max_size=vocab_size)

    text_pipeline = lambda x: vocab(tokenizer(x))

    def collate_batch(batch):
        labels, texts = [], []
        for item in batch:
            labels.append(item[label_field])
            processed_text = torch.tensor(text_pipeline(item[text_field]), dtype=torch.long)
            texts.append(processed_text)

        labels = torch.tensor(labels, dtype=torch.long)
        # Pad sequences to the length of the longest sequence in the batch
        padded_texts = nn.utils.rnn.pad_sequence(texts, padding_value=vocab.pad_idx, batch_first=True)
        # Truncate to max_len
        padded_texts = padded_texts[:, :max_len]

        return labels.to(device), padded_texts.to(device)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)

    return train_loader, val_loader, test_loader, vocab, num_classes

def get_ptb_data(batch_size: int, device: str, vocab_size: int = 10000):
    """
    Downloads, processes, and batches the PennTreebank dataset.
    """
    base_url = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/"
    train_file, val_file, test_file = "ptb.train.txt", "ptb.valid.txt", "ptb.test.txt"
    os.makedirs("data", exist_ok=True)
    train_path, val_path, test_path = os.path.join("data", train_file), os.path.join("data", val_file), os.path.join("data", test_file)

    download_file(base_url + train_file, train_path)
    download_file(base_url + val_file, val_path)
    download_file(base_url + test_file, test_path)

    tokenizer = basic_english_tokenizer
    counter = Counter()
    for tokens in read_data(train_path, tokenizer):
        counter.update(tokens)
    vocab = Vocab(counter, max_size=vocab_size, specials=['<unk>'])

    def get_data_tensor(filepath):
        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip() == '': continue
                data.extend(vocab(tokenizer(line)))
        return torch.tensor(data, dtype=torch.long)

    def batchify(data_tensor, bsz):
        seq_len = data_tensor.size(0) // bsz
        data_tensor = data_tensor[:seq_len * bsz]
        return data_tensor.view(bsz, seq_len).t().contiguous().to(device)

    train_data = batchify(get_data_tensor(train_path), batch_size)
    val_data = batchify(get_data_tensor(val_path), batch_size)
    test_data = batchify(get_data_tensor(test_path), batch_size)

    return train_data, val_data, test_data, vocab

def get_batch(source: torch.Tensor, i: int, bptt: int):
    seq_len = min(bptt, len(source) - 1 - i)
    data = source[i:i+seq_len]
    target = source[i+1:i+1+seq_len].reshape(-1)
    return data, target

def get_squad_data(tokenizer, batch_size=16):
    """
    Downloads and processes the SQuAD dataset for Question Answering.
    """
    dataset = load_dataset("squad")
    raw_val_dataset = dataset["validation"]

    def preprocess_function(examples):
        questions = [q.strip() for q in examples["question"]]
        inputs = tokenizer(
            questions, examples["context"], max_length=384,
            truncation="only_second", return_offsets_mapping=True, padding="max_length"
        )
        offset_mapping = inputs.pop("offset_mapping")
        answers = examples["answers"]
        start_positions, end_positions = [], []

        for i, offset in enumerate(offset_mapping):
            answer = answers[i]
            if not answer["answer_start"]:
                start_positions.append(0)
                end_positions.append(0)
                continue

            start_char, end_char = answer["answer_start"][0], answer["answer_start"][0] + len(answer["text"][0])
            sequence_ids = inputs.sequence_ids(i)

            idx = 0
            while sequence_ids[idx] != 1: idx += 1
            context_start = idx
            while sequence_ids[idx] == 1: idx += 1
            context_end = idx - 1

            if offset[context_start][0] > end_char or offset[context_end][1] < start_char:
                start_positions.append(0)
                end_positions.append(0)
            else:
                idx = context_start
                while idx <= context_end and offset[idx][0] <= start_char: idx += 1
                start_positions.append(idx - 1)
                idx = context_end
                while idx >= context_start and offset[idx][1] >= end_char: idx -= 1
                end_positions.append(idx + 1)

        inputs["start_positions"] = start_positions
        inputs["end_positions"] = end_positions
        return inputs

    processed_datasets = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)
    train_dataset = processed_datasets["train"].with_format("torch")
    val_dataset = processed_datasets["validation"].with_format("torch")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, raw_val_dataset

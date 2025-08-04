#!/usr/bin/env python3
"""
A Rigorous Experiment for Learned Token Encoding

This script implements a scientifically sound comparison between:
1. A learned token encoding approach.
2. An autoencoder-based compression baseline.

It uses:
- Real-world data (Penn Treebank) via `data_loader.py`.
- Proper Transformer-based models via `model.py`.
- Standard PyTorch training and evaluation loops.
- Statistical analysis over multiple runs.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import math
import json
from scipy import stats
import numpy as np

# Import from our custom modules
from model import LearnedEncodingModel, AutoencoderBaselineModel, Autoencoder
from data_loader import get_processed_data, get_batch

# --- Configuration ---
# Use a dataclass or a simple dictionary for configuration management
# This makes it easy to adjust hyperparameters
CONFIG = {
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "batch_size": 20,
    "eval_batch_size": 10,
    "bptt": 35,  # Sequence length
    "vocab_size": 10000,
    "original_embedding_dim": 200,
    "transformer_nhead": 2,
    "transformer_nhid": 200,
    "transformer_nlayers": 2,
    "transformer_dropout": 0.2,
    "learning_rate": 0.001,
    "epochs": 5, # A reasonable number for a full run
    "autoencoder_epochs": 3, # Fewer epochs for pre-training
    "num_runs": 3, # Number of runs for statistical analysis
    "compression_ratios": [2, 4, 8, 16],
    "results_file": "rigorous_experiment_results.json"
}

# --- 1. Autoencoder Pre-training Phase ---
def train_autoencoder(vocab_size, train_data, original_dim, compressed_dim, config):
    """
    Trains the autoencoder for the baseline model.
    It learns to compress and reconstruct a standard embedding layer.
    """
    print(f"--- Pre-training Autoencoder ({original_dim}D -> {compressed_dim}D) ---")
    device = config['device']

    # The autoencoder is trained on top of a full-sized embedding layer.
    # We train them jointly to learn a good compression.
    full_embedding = nn.Embedding(vocab_size, original_dim).to(device)
    autoencoder = Autoencoder(original_dim, compressed_dim).to(device)

    params = list(full_embedding.parameters()) + list(autoencoder.parameters())
    optimizer = torch.optim.Adam(params, lr=config['learning_rate'])
    criterion = nn.MSELoss()

    full_embedding.train()
    autoencoder.train()

    for epoch in range(config['autoencoder_epochs']):
        epoch_loss = 0
        start_time = time.time()
        num_batches = 0

        for i in range(0, train_data.size(0) - 1, config['bptt']):
            data, _ = get_batch(train_data, i, config['bptt'])
            optimizer.zero_grad()

            # Get the original embeddings
            original_embeddings = full_embedding(data)

            # Reconstruct them with the autoencoder
            reconstructed_embeddings = autoencoder(original_embeddings)

            loss = criterion(reconstructed_embeddings, original_embeddings.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_epoch_loss = epoch_loss / num_batches
        elapsed = time.time() - start_time
        print(f"| Autoencoder Epoch {epoch+1:d}/{config['autoencoder_epochs']:d} | loss {avg_epoch_loss:.4f} | time: {elapsed:.2f}s")

    # The temporary embedding layer is discarded. We only need the trained autoencoder.
    return autoencoder

# --- 2. Downstream Task Training and Evaluation ---
def train_and_evaluate(model, train_data, val_data, test_data, vocab_size, config):
    """
    Trains a given model on the downstream task and evaluates it.
    Returns final test perplexity.
    """
    print(f"--- Training Model: {model.__class__.__name__} ---")
    device = config['device']
    lr = config['learning_rate']
    epochs = config['epochs']
    bptt = config['bptt']

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    def train_epoch():
        model.train()
        total_loss = 0.
        start_time = time.time()
        num_batches = 0
        for i in range(0, train_data.size(0) - 1, bptt):
            data, targets = get_batch(train_data, i, bptt)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output.view(-1, vocab_size), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        return total_loss / num_batches

    def evaluate(eval_model, data_source):
        eval_model.eval()
        total_loss = 0.
        num_batches = 0
        with torch.no_grad():
            for i in range(0, data_source.size(0) - 1, bptt):
                data, targets = get_batch(data_source, i, bptt)
                output = eval_model(data)
                total_loss += len(data) * criterion(output.view(-1, vocab_size), targets).item()
                num_batches += len(data)
        return total_loss / num_batches

    best_val_loss = float('inf')
    best_model = None

    for epoch in range(1, epochs + 1):
        epoch_start_time = time.time()
        train_loss = train_epoch()
        val_loss = evaluate(model, val_data)

        print('-' * 89)
        print(f'| end of epoch {epoch:3d} | time: {time.time() - epoch_start_time:5.2f}s | '
              f'train loss {train_loss:5.2f} | '
              f'valid loss {val_loss:5.2f} | valid ppl {math.exp(val_loss):8.2f}')
        print('-' * 89)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = model.state_dict() # Save the best model state

    # Load the best model state before final evaluation
    model.load_state_dict(best_model)
    test_loss = evaluate(model, test_data)
    print('=' * 89)
    print(f'| End of training | test loss {test_loss:5.2f} | test ppl {math.exp(test_loss):8.2f}')
    print('=' * 89)

    return math.exp(test_loss)

# --- 3. Main Experiment Orchestration ---
def run_experiment():
    """
    Orchestrates the full experiment, iterating through compression ratios,
    running multiple trials, and saving results.
    """
    print("🔬 Starting Rigorous Experiment 🔬")
    print(f"Device: {CONFIG['device']}")

    # Load data
    train_data, val_data, test_data, vocab = get_processed_data(
        batch_size=CONFIG['batch_size'],
        device=CONFIG['device'],
        vocab_size=CONFIG['vocab_size']
    )

    all_results = {}

    for ratio in CONFIG['compression_ratios']:
        print(f"\n" + "="*60)
        print(f"Testing Compression Ratio: {ratio}:1")
        print("="*60)

        compressed_dim = CONFIG['original_embedding_dim'] // ratio

        learned_model_perplexities = []
        baseline_model_perplexities = []

        for i in range(CONFIG['num_runs']):
            print(f"\n--- Run {i+1}/{CONFIG['num_runs']} for ratio {ratio}:1 ---")

            # --- Train and Evaluate Learned Encoding Model ---
            learned_model = LearnedEncodingModel(
                vocab_size=CONFIG['vocab_size'],
                embedding_dim=compressed_dim,
                nhead=CONFIG['transformer_nhead'],
                nhid=CONFIG['transformer_nhid'],
                nlayers=CONFIG['transformer_nlayers'],
                dropout=CONFIG['transformer_dropout']
            ).to(CONFIG['device'])

            perplexity = train_and_evaluate(
                model=learned_model,
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
                vocab_size=CONFIG['vocab_size'],
                config=CONFIG
            )
            learned_model_perplexities.append(perplexity)

            # --- Train and Evaluate Autoencoder Baseline Model ---
            trained_autoencoder = train_autoencoder(
                vocab_size=CONFIG['vocab_size'],
                train_data=train_data,
                original_dim=CONFIG['original_embedding_dim'],
                compressed_dim=compressed_dim,
                config=CONFIG
            )

            baseline_model = AutoencoderBaselineModel(
                vocab_size=len(vocab),
                original_embedding_dim=CONFIG['original_embedding_dim'],
                compressed_embedding_dim=compressed_dim,
                nhead=CONFIG['transformer_nhead'],
                nlayers=CONFIG['transformer_nlayers'],
                nhid=CONFIG['transformer_nhid'],
                autoencoder=trained_autoencoder,
                dropout=CONFIG['transformer_dropout']
            ).to(CONFIG['device'])

            perplexity = train_and_evaluate(
                model=baseline_model,
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
                vocab_size=CONFIG['vocab_size'],
                config=CONFIG
            )
            baseline_model_perplexities.append(perplexity)

        # --- 4. Analyze and Save Results for this ratio ---
        mean_learned_ppl = np.mean(learned_model_perplexities)
        std_learned_ppl = np.std(learned_model_perplexities)
        mean_baseline_ppl = np.mean(baseline_model_perplexities)
        std_baseline_ppl = np.std(baseline_model_perplexities)

        # Perform t-test for statistical significance
        ttest_stat, p_value = stats.ttest_ind(learned_model_perplexities, baseline_model_perplexities)

        # Parameter counts
        # Note: We re-instantiate the models to count parameters without trained weights
        learned_model_to_count = LearnedEncodingModel(
            vocab_size=CONFIG['vocab_size'], embedding_dim=compressed_dim,
            nhead=CONFIG['transformer_nhead'], nhid=CONFIG['transformer_nhid'],
            nlayers=CONFIG['transformer_nlayers'], dropout=0
        )
        learned_params = sum(p.numel() for p in learned_model_to_count.parameters() if p.requires_grad)

        # For the baseline, we need a dummy autoencoder to instantiate it
        dummy_ae = Autoencoder(CONFIG['original_embedding_dim'], compressed_dim)
        baseline_model_to_count = AutoencoderBaselineModel(
            vocab_size=CONFIG['vocab_size'], original_embedding_dim=CONFIG['original_embedding_dim'],
            compressed_embedding_dim=compressed_dim, nhead=CONFIG['transformer_nhead'],
            nlayers=CONFIG['transformer_nlayers'], nhid=CONFIG['transformer_nhid'],
            autoencoder=dummy_ae, dropout=0
        )
        baseline_params = sum(p.numel() for p in baseline_model_to_count.parameters() if p.requires_grad)

        memory_savings = (baseline_params - learned_params) / baseline_params * 100

        print("\n" + "-"*60)
        print(f"Analysis for {ratio}:1 Compression")
        print(f"  Learned Model PPL:      {mean_learned_ppl:.2f} ± {std_learned_ppl:.2f}")
        print(f"  Autoencoder Model PPL:  {mean_baseline_ppl:.2f} ± {std_baseline_ppl:.2f}")
        print(f"  t-statistic: {ttest_stat:.4f}, p-value: {p_value:.4f}")
        print(f"  Learned Params:         {learned_params:,}")
        print(f"  Baseline Params:        {baseline_params:,}")
        print(f"  Memory Savings:         {memory_savings:.2f}%")
        print("-" * 60)

        all_results[f"{ratio}:1"] = {
            "compression_ratio": ratio,
            "learned_model": {
                "mean_perplexity": mean_learned_ppl,
                "std_perplexity": std_learned_ppl,
                "perplexities": learned_model_perplexities,
                "params": learned_params
            },
            "autoencoder_baseline": {
                "mean_perplexity": mean_baseline_ppl,
                "std_perplexity": std_baseline_ppl,
                "perplexities": baseline_model_perplexities,
                "params": baseline_params
            },
            "analysis": {
                "perplexity_difference": mean_learned_ppl - mean_baseline_ppl,
                "t_statistic": ttest_stat,
                "p_value": p_value,
                "is_significant": p_value < 0.05,
                "memory_savings_percent": memory_savings
            }
        }

    # Save all results to a file
    print(f"\n💾 Saving final results to {CONFIG['results_file']}...")
    with open(CONFIG['results_file'], 'w') as f:
        json.dump(all_results, f, indent=4)

    print("\n🎉 Experiment Complete! 🎉")


if __name__ == "__main__":
    run_experiment()

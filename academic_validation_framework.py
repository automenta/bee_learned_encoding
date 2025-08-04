#!/usr/bin/env python3
"""
Research Validation Framework for Learned Encoding Paper
This framework runs REAL experiments to test:

1. Compression scaling for Language Modeling
2. Compression scaling for Classification
"""

import json
import time
import random
import math
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import LearnedEncodingModel, Autoencoder, AutoencoderBaselineModel
from data_loader import get_lm_data, get_imdb_data, get_batch

DEVICE = "cpu"

@dataclass
class ValidationConfig:
    compression_ratios: List[float] = field(default_factory=lambda: [2.0, 4.0, 8.0])
    vocabulary_sizes: List[int] = field(default_factory=lambda: [2500, 5000, 10000])
    model_architectures: List[Dict] = field(default_factory=lambda: [
        {'layers': 2, 'hidden_dim': 128, 'name': 'small'},
        {'layers': 4, 'hidden_dim': 256, 'name': 'medium'},
    ])
    dataset_name: str = 'penn_treebank'
    num_independent_runs: int = 1
    epochs: int = 1
    bptt: int = 35
    batch_size: int = 20
    original_embedding_dim: int = 128

def train_lm(model, train_data, bptt, criterion, optimizer, epoch):
    model.train()
    total_loss = 0.
    start_time = time.time()
    num_batches = train_data.size(0) // bptt
    for batch, i in enumerate(range(0, train_data.size(0) - 1, bptt)):
        data, targets = get_batch(train_data, i, bptt)
        optimizer.zero_grad()
        output = model(data.t())
        loss = criterion(output.view(-1, output.size(-1)), targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        total_loss += loss.item()

def evaluate_lm(model, eval_data, bptt, criterion):
    model.eval()
    total_loss = 0.
    with torch.no_grad():
        for i in range(0, eval_data.size(0) - 1, bptt):
            data, targets = get_batch(eval_data, i, bptt)
            output = model(data.t())
            output_flat = output.view(-1, output.size(-1))
            total_loss += len(data) * criterion(output_flat, targets).item()
    return total_loss / (len(eval_data) - 1)

def train_classifier(model, train_dataloader, criterion, optimizer, epoch):
    model.train()
    for idx, (text, labels) in enumerate(train_dataloader):
        optimizer.zero_grad()
        output = model(text)
        loss = criterion(output, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

def evaluate_classifier(model, val_dataloader, criterion):
    model.eval()
    total_loss = 0.
    total_acc = 0.
    num_samples = len(val_dataloader.dataset)
    with torch.no_grad():
        for text, labels in val_dataloader:
            output = model(text)
            loss = criterion(output, labels)
            total_loss += loss.item() * len(labels)
            preds = torch.round(torch.sigmoid(output))
            total_acc += (preds == labels).sum().item()
    return total_loss / num_samples, total_acc / num_samples

class AcademicValidationFramework:
    def __init__(self, config: ValidationConfig, results: Dict = None):
        self.config = config
        self.results = results if results is not None else {}
        print(f"🎓 Academic Validation Framework Initialized for {config.dataset_name}")

    def _run_single_trial(self, experiment_params: Dict, task_type: str) -> Dict:
        print(f"    Running {task_type} trial with params: {experiment_params}")
        torch.manual_seed(experiment_params['seed'])

        if task_type == 'language_modeling':
            train_data, val_data, _, vocab = get_lm_data(
                self.config.dataset_name, self.config.batch_size, DEVICE, experiment_params['vocab_size']
            )
        elif task_type == 'classification':
            train_data, val_data, vocab = get_imdb_data(
                self.config.batch_size, DEVICE, experiment_params['vocab_size']
            )
        else:
            raise ValueError(f"Unknown task type: {task_type}")

        vocab_size = len(vocab)
        model_config = experiment_params['architecture']
        
        model_args = {'vocab_size': vocab_size, 'nhead': 2, 'nlayers': model_config['layers'],
                      'nhid': model_config['hidden_dim'], 'task_type': task_type}
        if task_type == 'classification':
            model_args['num_classes'] = 1

        if experiment_params['approach'] == 'learned':
            model = LearnedEncodingModel(embedding_dim=experiment_params['embedding_dim'], **model_args).to(DEVICE)
        else:
            autoencoder = Autoencoder(self.config.original_embedding_dim, experiment_params['embedding_dim']).to(DEVICE)
            model = AutoencoderBaselineModel(
                original_embedding_dim=self.config.original_embedding_dim,
                compressed_embedding_dim=experiment_params['embedding_dim'],
                autoencoder=autoencoder, **model_args
            ).to(DEVICE)

        criterion = nn.CrossEntropyLoss() if task_type == 'language_modeling' else nn.BCEWithLogitsLoss()
        optimizer = optim.AdamW(model.parameters(), lr=0.001)

        for epoch in range(1, self.config.epochs + 1):
            if task_type == 'language_modeling':
                train_lm(model, train_data, self.config.bptt, criterion, optimizer, epoch)
                val_loss = evaluate_lm(model, val_data, self.config.bptt, criterion)
                final_metric = math.exp(val_loss)
            else:
                train_classifier(model, train_data, criterion, optimizer, epoch)
                val_loss, val_acc = evaluate_classifier(model, val_data, criterion)
                final_metric = val_acc
            print(f'| epoch {epoch:3d} | final metric: {final_metric:.3f}')
        
        return {'perplexity': final_metric} if task_type == 'language_modeling' else {'accuracy': final_metric}

    def _compute_statistical_metrics(self, learned_results, traditional_results, metric_name):
        learned_mean = statistics.mean(learned_results)
        learned_std = statistics.stdev(learned_results) if len(learned_results) > 1 else 0.0
        traditional_mean = statistics.mean(traditional_results)
        traditional_std = statistics.stdev(traditional_results) if len(traditional_results) > 1 else 0.0
        n = len(learned_results)
        if n > 1:
            t_critical = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(n, 1.96)
            learned_ci = t_critical * learned_std / math.sqrt(n)
            traditional_ci = t_critical * traditional_std / math.sqrt(n)
        else:
            learned_ci, traditional_ci = 0.0, 0.0
        return {f'learned_mean_{metric_name}': learned_mean, 'learned_ci': learned_ci,
                f'traditional_mean_{metric_name}': traditional_mean, 'traditional_ci': traditional_ci}

    def _run_study(self, study_name: str, iter_param_name: str, iter_param_values: List, task_type: str, metric_name: str, base_params: Dict):
        print(f"\n🔬 Running {study_name} for {self.config.dataset_name}")
        self.results[study_name] = {}
        for value in iter_param_values:
            print(f"  - Testing {iter_param_name} = {value}")
            learned_results, traditional_results = [], []
            for run in range(self.config.num_independent_runs):
                current_params = base_params.copy()
                current_params[iter_param_name] = value
                if iter_param_name == 'compression_ratio':
                    current_params['embedding_dim'] = int(self.config.original_embedding_dim / value)

                res_learned = self._run_single_trial({**current_params, 'approach': 'learned', 'seed': 42 + run}, task_type)
                learned_results.append(res_learned[metric_name])
                res_ae = self._run_single_trial({**current_params, 'approach': 'autoencoder', 'seed': 42 + run}, task_type)
                traditional_results.append(res_ae[metric_name])

            stats = self._compute_statistical_metrics(learned_results, traditional_results, metric_name)
            self.results[study_name][value] = stats
            print(f"    📊 Learned {metric_name.upper()}: {stats[f'learned_mean_{metric_name}']:.3f} | Autoencoder {metric_name.upper()}: {stats[f'traditional_mean_{metric_name}']:.3f}")

    def run_lm_compression_scaling(self):
        self._run_study('lm_compression_scaling', 'compression_ratio', self.config.compression_ratios,
                        'language_modeling', 'perplexity',
                        {'vocab_size': self.config.vocabulary_sizes[0], 'architecture': self.config.model_architectures[0]})

    def run_classification_compression_scaling(self):
        self._run_study('classification_compression_scaling', 'compression_ratio', self.config.compression_ratios,
                        'classification', 'accuracy',
                        {'vocab_size': 10000, 'architecture': self.config.model_architectures[0]})

    def save_results(self, filename: str):
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\n💾 Results for {self.config.dataset_name} saved to {filename}")

def main():
    print("🚀 Starting Enhanced Academic Validation")

    master_results = {}

    # --- LM: WikiText-2 Run ---
    print("\n" + "="*30 + " LM: WIKITEXT-2 RUN " + "="*30)
    config_wt2 = ValidationConfig(
        dataset_name='wikitext2',
        compression_ratios=[4.0, 8.0, 16.0, 32.0],
        num_independent_runs=1,
        epochs=1
    )
    validator_wt2 = AcademicValidationFramework(config_wt2, results=master_results)
    validator_wt2.run_lm_compression_scaling()

    # --- Classification: IMDB Run ---
    print("\n" + "="*30 + " CLASSIFICATION: IMDB RUN " + "="*30)
    config_imdb = ValidationConfig(
        dataset_name='imdb',
        compression_ratios=[8.0, 16.0, 32.0, 64.0],
        num_independent_runs=1,
        epochs=1,
        batch_size=16
    )
    validator_imdb = AcademicValidationFramework(config_imdb, results=master_results)
    validator_imdb.run_classification_compression_scaling()

    # Save the consolidated results
    with open("comprehensive_results.json", 'w') as f:
        json.dump(master_results, f, indent=2)
    print(f"\n💾 All results saved to comprehensive_results.json")

    print(f"\n🏁 Academic Validation Complete!")

if __name__ == "__main__":
    main()

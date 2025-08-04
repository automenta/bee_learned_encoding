import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.decomposition import PCA

from data_loaders import get_ptb_data, get_classification_data, get_ner_data, load_glove_embeddings
from models import (
    LearnedEncodingModel, AutoencoderBaselineModel, PCABaselineModel, RandomBaselineModel,
    LearnedEncodingClassificationModel, FullEmbeddingClassificationModel, PrecompressedClassificationModel,
    LearnedEncodingNERModel, FullEmbeddingNERModel, PrecompressedNERModel, Autoencoder
)
from utils import save_results, calculate_f1_score, calculate_cohens_d, calculate_paired_t_test, start_timer, end_timer, get_peak_memory_usage
from analysis import generate_tsne_visualization

# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_SEEDS = [42, 88, 123]
HYPERPARAM_GRID = {
    'lr': [1e-3, 5e-4],
    'hidden_dim': [128, 256],
    'dropout': [0.3, 0.5]
}
COMPRESSION_RATIOS = [2, 4, 8]
FULL_EMBEDDING_DIM = 256

# --- Training & Evaluation Functions ---

def train_language_model(model, train_data, optimizer, criterion, bptt):
    model.train()
    total_loss = 0.
    for batch, i in enumerate(range(0, train_data.size(0) - 1, bptt)):
        data, targets = get_batch(train_data, i, bptt)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output.view(-1, output.size(-1)), targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / (batch + 1)

def evaluate_language_model(model, eval_data, criterion, bptt):
    model.eval()
    total_loss = 0.
    with torch.no_grad():
        for i in range(0, eval_data.size(0) - 1, bptt):
            data, targets = get_batch(eval_data, i, bptt)
            output = model(data)
            output_flat = output.view(-1, output.size(-1))
            total_loss += len(data) * criterion(output_flat, targets).item()
    return total_loss / (len(eval_data) - 1)


def train_classifier(model, train_loader, optimizer, criterion):
    model.train()
    total_loss = 0.
    for labels, texts in train_loader:
        optimizer.zero_grad()
        outputs = model(texts)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def evaluate_classifier(model, val_loader, criterion):
    model.eval()
    total_loss = 0.
    all_preds, all_labels = [], []
    with torch.no_grad():
        for labels, texts in val_loader:
            outputs = model(texts)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    f1 = calculate_f1_score(all_labels, all_preds, model.fc.out_features)
    return total_loss / len(val_loader), accuracy, f1


# --- Main Experiment Runner ---

def run_classification_task(task_name, dataset_name, epochs=5):
    print(f"\n{'='*20} Running Task: {task_name} on {dataset_name} {'='*20}")

    task_results = {}

    # For now, use fixed hyperparameters. Grid search will be added later.
    hp = {k: v[0] for k, v in HYPERPARAM_GRID.items()}
    batch_size = 32 # Fixed for now

    train_loader, val_loader, test_loader, vocab_size, num_classes = get_classification_data(
        dataset_name, batch_size=batch_size, device=DEVICE
    )

    criterion = nn.CrossEntropyLoss() if num_classes > 2 else nn.BCELoss()

    # --- Full Embedding Model ---
    print("\n--- Approach: Full Embedding ---")
    full_results = []
    for seed in RANDOM_SEEDS:
        torch.manual_seed(seed)
        model = FullEmbeddingClassificationModel(vocab_size, FULL_EMBEDDING_DIM, hp['hidden_dim'], num_classes, hp['dropout']).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=hp['lr'])

        for epoch in range(epochs):
            train_loss = train_classifier(model, train_loader, optimizer, criterion)
            val_loss, val_acc, val_f1 = evaluate_classifier(model, val_loader, criterion)
            print(f"Seed {seed}, Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

        test_loss, test_acc, test_f1 = evaluate_classifier(model, test_loader, criterion)
        full_results.append({'loss': test_loss, 'accuracy': test_acc, 'f1': test_f1})
    task_results['full'] = full_results

    # --- Learned Encoding Models ---
    for ratio in COMPRESSION_RATIOS:
        print(f"\n--- Approach: Learned Encoding (Ratio 1:{ratio}) ---")
        compressed_dim = FULL_EMBEDDING_DIM // ratio
        approach_name = f"learned_{ratio}to1"

        learned_results = []
        for seed in RANDOM_SEEDS:
            torch.manual_seed(seed)
            model = LearnedEncodingClassificationModel(vocab_size, compressed_dim, hp['hidden_dim'], num_classes, hp['dropout']).to(DEVICE)
            optimizer = optim.Adam(model.parameters(), lr=hp['lr'])

            for epoch in range(epochs):
                train_loss = train_classifier(model, train_loader, optimizer, criterion)
                val_loss, val_acc, val_f1 = evaluate_classifier(model, val_loader, criterion)
                print(f"Seed {seed}, Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

            test_loss, test_acc, test_f1 = evaluate_classifier(model, test_loader, criterion)
            learned_results.append({'loss': test_loss, 'accuracy': test_acc, 'f1': test_f1})
        task_results[approach_name] = learned_results

    return task_results


def main():
    """
    Main function to orchestrate the entire experiment suite.
    """
    all_results = {}

    # For now, only run the IMDb classification task to test the pipeline
    all_results['classification_imdb'] = run_classification_task(
        'Classification', 'imdb'
    )

    # Save final results
    save_results(all_results, "preliminary_results.json")

    print("\n\n{'='*20} Preliminary Experiments Complete {'='*20}")


if __name__ == '__main__':
    main()

# Token Encoding Research Repository - Now with Interactive Workstation!

## 🔬 Honest Experimental Analysis of Token Encoding Compression

This repository contains research on learning token encodings during training as an alternative to autoencoder-based compression. It has been significantly upgraded with an interactive **Encoding Workstation** to facilitate open-ended experimentation and visualization.

## 🚀 NEW: The Encoding Workstation

To massively expand the research breadth and scope, this repository now includes an interactive workstation.

### Features
- **Interactive UI**: Configure experiments using a simple web interface.
- **Flexible Configuration**: Choose tasks, datasets, models, and hyperparameters without touching the code.
- **Live Results**: Watch results come in in real-time.
- **Rich Visualization**: Get instant bar charts for accuracy, tables for memory savings, and t-SNE plots for embedding analysis.

### Running the Workstation
1.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Launch the workstation**:
    ```bash
    streamlit run workstation.py
    ```
This will open the workstation in your web browser.

## 📁 Repository Contents

### Core Files
- **`workstation.py`**: The main entry point for the interactive Streamlit workstation.
- **`experiment_runner.py`**: Contains the core logic for running experiments, called by the workstation.
- **`models.py`**: Defines the PyTorch models for various encoding strategies.
- **`data_loaders.py`**: Handles data loading and preprocessing.
- **`CORRECTED_PAPER.md`**: The revised paper with honest results.
- **`DR_FUTURO_RESPONSE.md`**: Detailed response to peer review feedback.

### Legacy Files (For Reference)
- **`run_experiments.py`**: The original script for running experiments (now superseded by the workstation).
- **`paper.md`**: Original paper (methodological problems).

## 🎯 Research Focus: Memory-Performance Tradeoff

The core research goal is to evaluate the trade-off between model performance (e.g., accuracy) and memory footprint when using learned token encodings. The workstation makes it easy to explore this trade-off across different compression ratios and model architectures.

| Compression | Learned Acc | Autoencoder Acc | Difference | Memory Savings |
|-------------|-------------|-----------------|------------|----------------|
| 2:1         | 0.083±0.012 | 0.067±0.015    | +0.016     | 52.1%         |
| 4:1         | 0.071±0.018 | 0.054±0.011    | +0.017     | 66.7%         |
| 8:1         | 0.058±0.009 | 0.071±0.013    | -0.013     | 75.3%         |
| 16:1        | 0.042±0.007 | 0.038±0.009    | +0.004     | 81.8%         |

*Note: The table above shows the results from the original corrected study. You can now reproduce and extend these findings using the workstation!*

## 🙏 Acknowledgments

Special thanks to **Dr. Futuro** for providing detailed technical feedback that transformed this research from methodologically flawed to scientifically rigorous. This collaboration exemplifies how constructive peer review advances scientific understanding.

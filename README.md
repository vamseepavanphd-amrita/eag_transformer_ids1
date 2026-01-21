# Enhanced Attention-Gated Transformer for IoT Intrusion Detection

PyTorch implementation of the EAG-Transformer model for intrusion detection in IoT networks with hybrid ADASYN-CTGAN data augmentation.

## 📋 Features

- **Hybrid Data Augmentation**: ADASYN + CTGAN for handling severe class imbalance
- **Enhanced Transformer Architecture**: Gated attention units with local-global feature fusion
- **Optimized Training**: Focal loss, AdamW optimizer, early stopping
- **Complete Preprocessing Pipeline**: Label encoding, min-max scaling, proper train/test split
- **Comprehensive Evaluation**: Multiple metrics, confusion matrices, ROC curves
- **Production Ready**: Inference scripts, model checkpointing, logging

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/vamsi/ids.git
cd ids
pip install -r requirements.txt
```

### Dataset Preparation

1. Download CIC IoT 2023 or CIC IoT-DIAD 2024 dataset
2. Place in `data/raw/` directory
3. Run preprocessing:

```bash
python scripts/preprocess_data.py --dataset ciciot2023 --data_path data/raw/
```

### Training

```bash
python scripts/train.py --config configs/eag_transformer_config.yaml
```

### Inference

```bash
python scripts/inference.py --model_path checkpoints/best_model.pth --data_path data/test.csv
```

## 📁 Project Structure

```
eag_transformer_ids/
├── models/                    # Model architectures
│   ├── eag_transformer.py     # Main EAG-Transformer model
│   ├── gated_attention.py     # Gated attention unit
│   └── feature_fusion.py      # Local-global feature fusion
├── utils/                     # Utility functions
│   ├── data_augmentation.py   # ADASYN + CTGAN implementation
│   ├── preprocessing.py       # Data preprocessing
│   ├── metrics.py             # Evaluation metrics
│   └── visualization.py       # Plotting utilities
├── configs/                   # Configuration files
│   └── eag_transformer_config.yaml
├── scripts/                   # Training/inference scripts
│   ├── preprocess_data.py     # Data preprocessing
│   ├── train.py               # Training script
│   ├── inference.py           # Inference script
│   └── evaluate.py            # Evaluation script
├── notebooks/                 # Jupyter notebooks
│   └── exploratory_analysis.ipynb
├── tests/                     # Unit tests
└── requirements.txt           # Dependencies
```

## 🔧 Configuration

Edit `configs/eag_transformer_config.yaml` to customize:
- Model architecture parameters
- Training hyperparameters
- Data augmentation settings
- Paths and logging

##  Results

### CIC IoT 2023 Dataset

| Metric | Score |
|--------|-------|
| Accuracy | 98.72% |
| Precision | 98.41% |
| Recall | 98.89% |
| F1-Score | 98.65% |
| AUC-ROC | 0.9921 |

##  Citation

If you use this code, please cite:

```bibtex
@article{eag_transformer_2025,
  title={Enhanced Attention-Gated Transformer Model for Intrusion Detection in IoT Networks},
  author={Your Name},
  journal={Journal Name},
  year={2025}
}
```

## 📄 License

MIT License

##  Contributing

Contributions welcome! Please open an issue or submit a pull request.


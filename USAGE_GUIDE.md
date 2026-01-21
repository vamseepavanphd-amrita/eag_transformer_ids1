# EAG-Transformer: Complete Usage Guide

## Quick Start (3 Steps)

### Step 1: Preprocess Data
```bash
python scripts/preprocess_data.py \
    --data_path data/raw/ciciot2023.csv \
    --target_col label \
    --config configs/eag_transformer_config.yaml
```

This will:
- Remove noisy values
- Encode categorical features
- Split into train/val/test (70/15/15)
- Normalize features with Min-Max scaling
- Save to `data/processed/`

### Step 2: Train Model
```bash
python scripts/train.py --config configs/eag_transformer_config.yaml
```

This will:
- Apply ADASYN-CTGAN augmentation to training set only
- Train EAG-Transformer with focal loss
- Use early stopping (patience=15)
- Save best model to `checkpoints/best_model.pth`
- Log training to TensorBoard

### Step 3: Run Inference
```bash
python scripts/inference.py \
    --model_path checkpoints/best_model.pth \
    --save_predictions \
    --save_metrics
```

This will:
- Load trained model
- Run inference on test set
- Calculate all metrics
- Save predictions and metrics to `results/`

## Detailed Documentation

### Configuration

Edit `configs/eag_transformer_config.yaml` to customize:

**Model Architecture:**
```yaml
model:
  d_model: 256          # Model dimension
  num_layers: 6         # Number of transformer layers
  num_heads: 8          # Attention heads
  d_k: 32              # Q/K/V dimension
  d_ff: 1024           # Feed-forward dimension
  dropout: 0.1         # Dropout rate
```

**Data Augmentation:**
```yaml
augmentation:
  method: "adasyn_ctgan"
  adasyn:
    alpha: 0.8         # Oversampling ratio
    beta: 0.3          # Target balance ratio
    k_neighbors: 5     # K-nearest neighbors
  ctgan:
    epochs: 300        # CTGAN training epochs
    batch_size: 500    # CTGAN batch size
```

**Training:**
```yaml
training:
  batch_size: 256
  num_epochs: 100
  learning_rate: 0.0001
  weight_decay: 0.0001
  focal_loss_gamma: 2.0
  early_stopping_patience: 15
```

### Data Format

Your CSV file should have:
- Feature columns (numerical or categorical)
- Target column (default name: 'label')

Example:
```
src_ip,dst_ip,protocol,src_port,dst_port,packet_count,byte_count,label
192.168.1.1,10.0.0.1,TCP,443,80,150,75000,Benign
172.16.0.5,10.0.0.2,UDP,53,1234,50,2500,DDoS
...
```

### Advanced Usage

#### Custom Dataset
```python
from utils.preprocessing import DataPreprocessor
import yaml

with open('configs/eag_transformer_config.yaml') as f:
    config = yaml.safe_load(f)

preprocessor = DataPreprocessor(config['data'])
data_dict = preprocessor.preprocess_pipeline(
    file_path='path/to/your/data.csv',
    target_col='your_label_column'
)
```

#### Custom Augmentation
```python
from utils.data_augmentation import HybridADASYNCTGAN

augmenter = HybridADASYNCTGAN(
    alpha=0.8,
    beta=0.3,
    k_neighbors=5,
    ctgan_epochs=300
)

X_balanced, y_balanced = augmenter.fit_resample(X_train, y_train)
```

#### Model Variants for Ablation Studies
```python
from models.eag_transformer import (
    create_eag_transformer,
    create_standard_transformer,
    create_transformer_without_pooling
)

# Full model
model = create_eag_transformer(config)

# Without gated attention
model_std = create_standard_transformer(config)

# Without attention pooling
model_no_pool = create_transformer_without_pooling(config)
```

#### Custom Training Loop
```python
import torch
from models.eag_transformer import create_eag_transformer
from utils.metrics import FocalLoss, compute_class_weights

# Setup
model = create_eag_transformer(config)
class_weights = compute_class_weights(y_train, num_classes)
criterion = FocalLoss(alpha=class_weights, gamma=2.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)

# Training loop
for epoch in range(num_epochs):
    model.train()
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
```

### Monitoring Training

#### TensorBoard
```bash
tensorboard --logdir logs/
```

Then open http://localhost:6006 in your browser.

#### Metrics Available:
- Training/Validation Loss
- Training/Validation Accuracy  
- Learning Rate
- Per-class metrics
- Confusion Matrix

### Output Files

After running the complete pipeline:

```
eag_transformer_ids/
├── data/
│   └── processed/
│       ├── X_train.npy
│       ├── X_val.npy
│       ├── X_test.npy
│       ├── y_train.npy
│       ├── y_val.npy
│       ├── y_test.npy
│       ├── scaler.pkl
│       ├── label_encoders.pkl
│       └── metadata.pkl
├── checkpoints/
│   └── best_model.pth
├── logs/
│   └── [tensorboard files]
└── results/
    ├── predictions.csv
    └── test_metrics.txt
```

## Troubleshooting

### CUDA Out of Memory
Reduce batch size in config:
```yaml
training:
  batch_size: 128  # or 64
```

### CTGAN Installation Issues
```bash
pip install --upgrade ctgan sdv
```

### Slow Training
- Enable mixed precision:
```yaml
hardware:
  mixed_precision: true
```
- Reduce model size:
```yaml
model:
  d_model: 128
  num_layers: 4
```

### Poor Performance
1. Check class balance after augmentation
2. Adjust augmentation parameters (alpha, beta)
3. Increase CTGAN training epochs
4. Try different focal loss gamma values

## Performance Benchmarks

### CIC IoT 2023 Dataset (NVIDIA A100)
- Training time: ~11.6 hours
- Inference: 2.34 ms per sample
- Memory: 624 MB
- Accuracy: 98.72%

### CIC IoT-DIAD 2024 Dataset
- Accuracy: 98.45%
- Precision: 98.17%
- Recall: 98.62%
- F1-Score: 98.39%

## Citation

If you use this code, please cite:

```bibtex
@article{eag_transformer_2025,
  title={Enhanced Attention-Gated Transformer Model for Intrusion Detection in IoT Networks},
  author={Your Name},
  journal={Journal Name},
  year={2025}
}
 


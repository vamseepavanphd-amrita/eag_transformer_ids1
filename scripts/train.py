"""
Training script for EAG-Transformer
"""

import os
import sys
import time
import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import joblib

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.eag_transformer import create_eag_transformer
from utils.metrics import FocalLoss, compute_class_weights, MetricsCalculator, get_predictions
from utils.data_augmentation import HybridADASYNCTGAN


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve."""
    
    def __init__(self, patience=15, min_delta=0, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score):
        if self.mode == 'min':
            score = -score
        
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        
        return self.early_stop


def train_epoch(model, dataloader, criterion, optimizer, device, scaler=None):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch_idx, (inputs, labels) in enumerate(progress_bar):
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        if scaler is not None:
            # Mixed precision training
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': total_loss / (batch_idx + 1),
            'acc': 100. * correct / total
        })
    
    epoch_loss = total_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = total_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def main(args):
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    print("="*60)
    print("EAG-TRANSFORMER TRAINING")
    print("="*60)
    print(f"Configuration: {args.config}")
    
    # Set random seeds
    seed = config.get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() and config['hardware']['device'] == 'cuda' else 'cpu')
    print(f"Using device: {device}")
    
    # Create directories
    os.makedirs(config['paths']['checkpoints'], exist_ok=True)
    os.makedirs(config['paths']['logs'], exist_ok=True)
    
    # Load preprocessed data
    print("\nLoading preprocessed data...")
    data_dir = config['paths']['processed_data']
    
    X_train = np.load(f"{data_dir}/X_train.npy")
    y_train = np.load(f"{data_dir}/y_train.npy")
    X_val = np.load(f"{data_dir}/X_val.npy")
    y_val = np.load(f"{data_dir}/y_val.npy")
    
    metadata = joblib.load(f"{data_dir}/metadata.pkl")
    num_features = metadata['num_features']
    num_classes = metadata['num_classes']
    class_names = metadata['class_names']
    
    print(f"  Training samples: {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")
    print(f"  Features: {num_features}")
    print(f"  Classes: {num_classes}")
    
    # Apply data augmentation to training set only
    if config['augmentation']['method'] == 'adasyn_ctgan':
        print("\nApplying ADASYN-CTGAN augmentation to training set...")
        augmenter = HybridADASYNCTGAN(
            alpha=config['augmentation']['adasyn']['alpha'],
            beta=config['augmentation']['adasyn']['beta'],
            k_neighbors=config['augmentation']['adasyn']['k_neighbors'],
            ctgan_epochs=config['augmentation']['ctgan']['epochs'],
            ctgan_batch_size=config['augmentation']['ctgan']['batch_size']
        )
        
        X_train, y_train = augmenter.fit_resample(X_train, y_train)
        
        print(f"\nAugmented training samples: {len(X_train)}")
    
    # Create datasets and dataloaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.LongTensor(y_val)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        pin_memory=config['data']['pin_memory']
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=config['data']['pin_memory']
    )
    
    # Create model
    print("\nCreating model...")
    model_config = {
        'input_dim': num_features,
        'num_classes': num_classes,
        **config['model']
    }
    model = create_eag_transformer(model_config)
    model = model.to(device)
    
    # Compute class weights for focal loss
    class_weights = compute_class_weights(y_train, num_classes)
    class_weights = class_weights.to(device)
    
    # Define loss function
    criterion = FocalLoss(
        alpha=class_weights,
        gamma=config['training']['focal_loss_gamma']
    )
    
    # Define optimizer
    if config['training']['optimizer'] == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
    else:
        optimizer = optim.Adam(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
    
    # Learning rate scheduler
    if config['training']['scheduler'] == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['training']['num_epochs']
        )
    else:
        scheduler = None
    
    # Mixed precision training
    scaler = None
    if config['hardware']['mixed_precision'] and device.type == 'cuda':
        scaler = torch.cuda.amp.GradScaler()
        print("Using mixed precision training")
    
    # TensorBoard writer
    writer = None
    if config['logging']['use_tensorboard']:
        writer = SummaryWriter(log_dir=config['paths']['logs'])
    
    # Early stopping
    early_stopping = EarlyStopping(
        patience=config['training']['early_stopping_patience'],
        mode='min'
    )
    
    # Training loop
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    
    best_val_loss = float('inf')
    best_val_acc = 0.0
    
    for epoch in range(config['training']['num_epochs']):
        print(f"\nEpoch {epoch+1}/{config['training']['num_epochs']}")
        print("-" * 60)
        
        start_time = time.time()
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        epoch_time = time.time() - start_time
        
        # Print epoch results
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"  Time: {epoch_time:.2f}s")
        
        # Log to TensorBoard
        if writer is not None:
            writer.add_scalar('Loss/train', train_loss, epoch)
            writer.add_scalar('Loss/val', val_loss, epoch)
            writer.add_scalar('Accuracy/train', train_acc, epoch)
            writer.add_scalar('Accuracy/val', val_acc, epoch)
            writer.add_scalar('Learning_rate', optimizer.param_groups[0]['lr'], epoch)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'config': config
            }
            
            checkpoint_path = os.path.join(config['paths']['checkpoints'], 'best_model.pth')
            torch.save(checkpoint, checkpoint_path)
            print(f"  ✓ Saved best model (Val Loss: {val_loss:.4f})")
        
        # Learning rate scheduler step
        if scheduler is not None:
            scheduler.step()
        
        # Early stopping
        if early_stopping(val_loss):
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break
    
    if writer is not None:
        writer.close()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    
    # Final evaluation on validation set
    print("\nFinal Evaluation on Validation Set:")
    model.load_state_dict(torch.load(checkpoint_path)['model_state_dict'])
    
    metrics_calc = MetricsCalculator(num_classes, class_names)
    y_true, y_pred, y_pred_proba = get_predictions(model, val_loader, device)
    metrics = metrics_calc.calculate_metrics(y_true, y_pred, y_pred_proba)
    metrics_calc.print_metrics(metrics, phase='Validation')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train EAG-Transformer')
    parser.add_argument('--config', type=str, default='configs/eag_transformer_config.yaml',
                        help='Path to configuration file')
    
    args = parser.parse_args()
    main(args)

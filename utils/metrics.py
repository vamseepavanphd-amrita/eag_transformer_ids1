"""
Loss functions and evaluation metrics for IoT intrusion detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: Class weights (tensor of shape [num_classes])
        gamma: Focusing parameter (default: 2.0)
        reduction: Reduction method ('mean', 'sum', or 'none')
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predictions (batch_size, num_classes)
            targets: Ground truth labels (batch_size,)
        Returns:
            Focal loss value
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = (1 - p_t) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def compute_class_weights(y_train, num_classes):
    """
    Compute class weights for imbalanced classification.
    
    Args:
        y_train: Training labels
        num_classes: Number of classes
        
    Returns:
        Tensor of class weights
    """
    from collections import Counter
    
    class_counts = Counter(y_train)
    total_samples = len(y_train)
    
    weights = []
    for i in range(num_classes):
        count = class_counts.get(i, 1)
        weight = total_samples / (num_classes * count)
        weights.append(weight)
    
    weights = torch.FloatTensor(weights)
    return weights


class MetricsCalculator:
    """
    Calculate comprehensive evaluation metrics.
    """
    
    def __init__(self, num_classes, class_names=None):
        self.num_classes = num_classes
        self.class_names = class_names if class_names is not None else [f"Class_{i}" for i in range(num_classes)]
    
    def calculate_metrics(self, y_true, y_pred, y_pred_proba=None):
        """
        Calculate all evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (for AUC-ROC)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        metrics['precision_per_class'] = precision_per_class
        metrics['recall_per_class'] = recall_per_class
        metrics['f1_per_class'] = f1_per_class
        
        # AUC-ROC (if probabilities provided)
        if y_pred_proba is not None:
            try:
                # One-vs-Rest AUC
                auc_scores = []
                for i in range(self.num_classes):
                    y_true_binary = (y_true == i).astype(int)
                    if len(np.unique(y_true_binary)) > 1:
                        auc = roc_auc_score(y_true_binary, y_pred_proba[:, i])
                        auc_scores.append(auc)
                metrics['auc_roc'] = np.mean(auc_scores) if auc_scores else 0.0
                metrics['auc_per_class'] = auc_scores
            except:
                metrics['auc_roc'] = 0.0
        
        # False Positive Rate
        cm = confusion_matrix(y_true, y_pred)
        fp = cm.sum(axis=0) - np.diag(cm)
        tn = cm.sum() - (cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm))
        fpr = fp / (fp + tn)
        metrics['fpr'] = np.mean(fpr)
        metrics['fpr_per_class'] = fpr
        
        # Confusion matrix
        metrics['confusion_matrix'] = cm
        
        return metrics
    
    def print_metrics(self, metrics, phase='Test'):
        """
        Print metrics in a formatted way.
        
        Args:
            metrics: Dictionary of metrics
            phase: Phase name (e.g., 'Test', 'Validation')
        """
        print(f"\n{'='*60}")
        print(f"{phase} Metrics")
        print('='*60)
        
        print(f"\nOverall Metrics:")
        print(f"  Accuracy:  {metrics['accuracy']*100:.2f}%")
        print(f"  Precision: {metrics['precision']*100:.2f}%")
        print(f"  Recall:    {metrics['recall']*100:.2f}%")
        print(f"  F1-Score:  {metrics['f1_score']*100:.2f}%")
        
        if 'auc_roc' in metrics:
            print(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")
        if 'fpr' in metrics:
            print(f"  FPR:       {metrics['fpr']*100:.2f}%")
        
        print(f"\nPer-Class Metrics:")
        print(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
        print('-'*60)
        
        for i in range(self.num_classes):
            class_name = self.class_names[i] if i < len(self.class_names) else f"Class_{i}"
            precision = metrics['precision_per_class'][i] * 100
            recall = metrics['recall_per_class'][i] * 100
            f1 = metrics['f1_per_class'][i] * 100
            print(f"{class_name:<20} {precision:>9.2f}% {recall:>9.2f}% {f1:>9.2f}%")
    
    def save_classification_report(self, y_true, y_pred, filepath):
        """
        Save classification report to file.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            filepath: Output file path
        """
        report = classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            digits=4
        )
        
        with open(filepath, 'w') as f:
            f.write(report)
        
        print(f"Classification report saved to {filepath}")


def get_predictions(model, dataloader, device):
    """
    Get predictions from model.
    
    Args:
        model: PyTorch model
        dataloader: DataLoader
        device: Device to use
        
    Returns:
        y_true, y_pred, y_pred_proba
    """
    model.eval()
    
    all_labels = []
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for batch in dataloader:
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                inputs, labels = batch
            else:
                inputs = batch
                labels = None
            
            inputs = inputs.to(device)
            
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            
            if labels is not None:
                all_labels.append(labels.numpy())
    
    all_preds = np.concatenate(all_preds)
    all_probs = np.concatenate(all_probs)
    
    if all_labels:
        all_labels = np.concatenate(all_labels)
        return all_labels, all_preds, all_probs
    else:
        return None, all_preds, all_probs

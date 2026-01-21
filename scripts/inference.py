"""
Inference script for EAG-Transformer
"""

import os
import sys
import argparse
import time
import torch
import numpy as np
import pandas as pd
import joblib
from torch.utils.data import TensorDataset, DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.eag_transformer import create_eag_transformer
from utils.metrics import MetricsCalculator, get_predictions


def load_model(checkpoint_path, device):
    """Load trained model from checkpoint."""
    print(f"Loading model from {checkpoint_path}...")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']
    
    # Load metadata
    metadata = joblib.load(f"{config['paths']['processed_data']}/metadata.pkl")
    
    # Create model
    model_config = {
        'input_dim': metadata['num_features'],
        'num_classes': metadata['num_classes'],
        **config['model']
    }
    
    model = create_eag_transformer(model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ Model loaded successfully")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Val Loss: {checkpoint['val_loss']:.4f}")
    print(f"  Val Acc: {checkpoint['val_acc']:.2f}%")
    
    return model, config, metadata


def load_test_data(config):
    """Load test data."""
    print("\nLoading test data...")
    
    data_dir = config['paths']['processed_data']
    
    X_test = np.load(f"{data_dir}/X_test.npy")
    y_test = np.load(f"{data_dir}/y_test.npy")
    
    print(f"  Test samples: {len(X_test)}")
    
    return X_test, y_test


def run_inference(model, X_test, device, batch_size=256):
    """Run inference on test data."""
    print("\nRunning inference...")
    
    test_dataset = TensorDataset(torch.FloatTensor(X_test))
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4
    )
    
    start_time = time.time()
    
    model.eval()
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for batch in test_loader:
            inputs = batch[0].to(device)
            
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    
    inference_time = time.time() - start_time
    
    all_preds = np.concatenate(all_preds)
    all_probs = np.concatenate(all_probs)
    
    avg_time_per_sample = (inference_time / len(X_test)) * 1000  # Convert to ms
    
    print(f"✓ Inference complete")
    print(f"  Total time: {inference_time:.2f}s")
    print(f"  Average time per sample: {avg_time_per_sample:.2f}ms")
    print(f"  Throughput: {len(X_test)/inference_time:.2f} samples/second")
    
    return all_preds, all_probs, avg_time_per_sample


def evaluate_predictions(y_test, y_pred, y_pred_proba, metadata):
    """Evaluate predictions."""
    print("\nEvaluating predictions...")
    
    metrics_calc = MetricsCalculator(
        num_classes=metadata['num_classes'],
        class_names=metadata['class_names']
    )
    
    metrics = metrics_calc.calculate_metrics(y_test, y_pred, y_pred_proba)
    metrics_calc.print_metrics(metrics, phase='Test')
    
    return metrics


def save_predictions(y_test, y_pred, y_pred_proba, metadata, output_path):
    """Save predictions to file."""
    print(f"\nSaving predictions to {output_path}...")
    
    results_df = pd.DataFrame({
        'true_label': [metadata['class_names'][y] for y in y_test],
        'predicted_label': [metadata['class_names'][y] for y in y_pred],
        'true_label_id': y_test,
        'predicted_label_id': y_pred
    })
    
    # Add probability for each class
    for i, class_name in enumerate(metadata['class_names']):
        results_df[f'prob_{class_name}'] = y_pred_proba[:, i]
    
    results_df.to_csv(output_path, index=False)
    print("✓ Predictions saved")


def main(args):
    print("="*60)
    print("EAG-TRANSFORMER INFERENCE")
    print("="*60)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model, config, metadata = load_model(args.model_path, device)
    
    # Load test data
    X_test, y_test = load_test_data(config)
    
    # Run inference
    y_pred, y_pred_proba, avg_time = run_inference(
        model, X_test, device,
        batch_size=args.batch_size
    )
    
    # Evaluate
    metrics = evaluate_predictions(y_test, y_pred, y_pred_proba, metadata)
    
    # Save predictions
    if args.save_predictions:
        output_path = args.output_path or os.path.join(
            config['paths']['results'],
            'predictions.csv'
        )
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        save_predictions(y_test, y_pred, y_pred_proba, metadata, output_path)
    
    # Save metrics
    if args.save_metrics:
        metrics_path = args.metrics_path or os.path.join(
            config['paths']['results'],
            'test_metrics.txt'
        )
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
        
        with open(metrics_path, 'w') as f:
            f.write("EAG-Transformer Test Results\n")
            f.write("="*60 + "\n\n")
            f.write(f"Accuracy: {metrics['accuracy']*100:.2f}%\n")
            f.write(f"Precision: {metrics['precision']*100:.2f}%\n")
            f.write(f"Recall: {metrics['recall']*100:.2f}%\n")
            f.write(f"F1-Score: {metrics['f1_score']*100:.2f}%\n")
            f.write(f"AUC-ROC: {metrics.get('auc_roc', 0):.4f}\n")
            f.write(f"FPR: {metrics.get('fpr', 0)*100:.2f}%\n")
            f.write(f"Inference Time: {avg_time:.2f}ms per sample\n")
        
        print(f"✓ Metrics saved to {metrics_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run inference with EAG-Transformer')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for inference')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Save predictions to file')
    parser.add_argument('--output_path', type=str, default=None,
                        help='Path to save predictions')
    parser.add_argument('--save_metrics', action='store_true',
                        help='Save metrics to file')
    parser.add_argument('--metrics_path', type=str, default=None,
                        help='Path to save metrics')
    
    args = parser.parse_args()
    main(args)

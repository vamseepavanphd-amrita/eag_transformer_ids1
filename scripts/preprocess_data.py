"""
Data preprocessing script
"""

import os
import sys
import argparse
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.preprocessing import DataPreprocessor


def main(args):
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    print("="*60)
    print("DATA PREPROCESSING")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(config['data'])
    
    # Run preprocessing pipeline
    data_dict = preprocessor.preprocess_pipeline(
        file_path=args.data_path,
        target_col=args.target_col,
        apply_augmentation=False  # Augmentation done separately
    )
    
    # Save preprocessed data
    output_dir = config['paths']['processed_data']
    preprocessor.save_preprocessed_data(data_dict, output_dir)
    
    print(f"\n✓ Preprocessed data saved to {output_dir}")
    print("\nNext steps:")
    print("  1. Run training: python scripts/train.py --config configs/eag_transformer_config.yaml")
    print("  2. Run inference: python scripts/inference.py --model_path checkpoints/best_model.pth")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess IoT intrusion detection data')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to raw dataset CSV file')
    parser.add_argument('--target_col', type=str, default='label',
                        help='Name of target column')
    parser.add_argument('--config', type=str, default='configs/eag_transformer_config.yaml',
                        help='Path to configuration file')
    
    args = parser.parse_args()
    main(args)

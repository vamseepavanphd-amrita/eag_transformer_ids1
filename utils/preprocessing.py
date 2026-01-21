"""
Data preprocessing utilities for IoT intrusion detection
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline.
    
    Steps:
    1. Handle missing values
    2. Encode categorical features
    3. Split data (train/val/test)
    4. Normalize features
    5. Apply augmentation (only on training set)
    """
    
    def __init__(self, config):
        self.config = config
        self.label_encoders = {}
        self.scaler = None
        self.feature_names = None
        self.class_names = None
        
    def load_data(self, file_path):
        """
        Load dataset from file.
        
        Args:
            file_path: Path to CSV file
            
        Returns:
            DataFrame with loaded data
        """
        print(f"Loading data from {file_path}...")
        
        try:
            df = pd.read_csv(file_path)
            print(f"Loaded {len(df)} samples with {len(df.columns)} features")
            return df
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            raise
    
    def handle_missing_values(self, df, method='drop'):
        """
        Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame
            method: 'drop', 'mean', or 'median'
            
        Returns:
            DataFrame with missing values handled
        """
        print("\nHandling missing values...")
        initial_shape = df.shape
        
        if method == 'drop':
            df = df.dropna()
        elif method == 'mean':
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        elif method == 'median':
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        
        print(f"  Shape before: {initial_shape}")
        print(f"  Shape after: {df.shape}")
        print(f"  Dropped {initial_shape[0] - df.shape[0]} rows")
        
        return df
    
    def remove_noisy_values(self, df, threshold=1e-10):
        """
        Remove extremely small or noisy values.
        
        Args:
            df: Input DataFrame
            threshold: Threshold for noise removal
            
        Returns:
            Cleaned DataFrame
        """
        print("\nRemoving noisy values...")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            # Replace very small values with 0
            df.loc[np.abs(df[col]) < threshold, col] = 0
        
        return df
    
    def encode_categorical_features(self, df, target_col='label'):
        """
        Encode categorical features using Label Encoding.
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            
        Returns:
            DataFrame with encoded features
        """
        print("\nEncoding categorical features...")
        
        # Identify categorical columns (excluding target)
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        categorical_cols = [col for col in categorical_cols if col != target_col]
        
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
            print(f"  Encoded {col}: {len(le.classes_)} unique values")
        
        # Encode target column separately
        if target_col in df.columns:
            le_target = LabelEncoder()
            df[target_col] = le_target.fit_transform(df[target_col].astype(str))
            self.label_encoders[target_col] = le_target
            self.class_names = le_target.classes_
            print(f"  Encoded target '{target_col}': {len(le_target.classes_)} classes")
            print(f"  Classes: {list(le_target.classes_)}")
        
        return df
    
    def split_data(self, df, target_col='label', 
                   train_size=0.70, val_size=0.15, test_size=0.15,
                   random_state=42):
        """
        Split data into train/validation/test sets.
        IMPORTANT: This happens BEFORE augmentation to prevent data leakage.
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            train_size: Training set proportion
            val_size: Validation set proportion
            test_size: Test set proportion
            random_state: Random seed
            
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        print("\nSplitting data...")
        print(f"  Train: {train_size*100:.0f}%")
        print(f"  Val: {val_size*100:.0f}%")
        print(f"  Test: {test_size*100:.0f}%")
        
        # Separate features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        self.feature_names = X.columns.tolist()
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
        
        # Second split: train vs val
        val_proportion = val_size / (train_size + val_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_proportion,
            random_state=random_state,
            stratify=y_temp
        )
        
        print(f"\nDataset sizes:")
        print(f"  Train: {len(X_train)} samples")
        print(f"  Val: {len(X_val)} samples")
        print(f"  Test: {len(X_test)} samples")
        
        # Print class distribution
        print(f"\nTrain set class distribution:")
        train_dist = y_train.value_counts().sort_index()
        for cls, count in train_dist.items():
            cls_name = self.class_names[cls] if self.class_names is not None else cls
            print(f"  Class {cls} ({cls_name}): {count} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def normalize_features(self, X_train, X_val, X_test, method='minmax'):
        """
        Normalize features using Min-Max or Standard scaling.
        Fit scaler on training set, apply to all sets.
        
        Args:
            X_train, X_val, X_test: Feature matrices
            method: 'minmax' or 'standard'
            
        Returns:
            Normalized feature matrices
        """
        print(f"\nNormalizing features using {method} scaling...")
        
        if method == 'minmax':
            self.scaler = MinMaxScaler()
        elif method == 'standard':
            self.scaler = StandardScaler()
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        # Fit on training set only
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame if input was DataFrame
        if isinstance(X_train, pd.DataFrame):
            X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
            X_val_scaled = pd.DataFrame(X_val_scaled, columns=X_val.columns)
            X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
        
        print("  Normalization complete")
        
        return X_train_scaled, X_val_scaled, X_test_scaled
    
    def preprocess_pipeline(self, file_path, target_col='label', apply_augmentation=False):
        """
        Complete preprocessing pipeline.
        
        Args:
            file_path: Path to dataset CSV
            target_col: Name of target column
            apply_augmentation: Whether to apply ADASYN-CTGAN (done separately)
            
        Returns:
            Preprocessed and split data
        """
        print("="*60)
        print("STARTING PREPROCESSING PIPELINE")
        print("="*60)
        
        # Step 1: Load data
        df = self.load_data(file_path)
        
        # Step 2: Handle missing values
        df = self.handle_missing_values(
            df, 
            method=self.config.get('handle_missing', 'drop')
        )
        
        # Step 3: Remove noisy values
        df = self.remove_noisy_values(df)
        
        # Step 4: Encode categorical features
        df = self.encode_categorical_features(df, target_col=target_col)
        
        # Step 5: Split data (BEFORE augmentation - critical for preventing leakage!)
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(
            df,
            target_col=target_col,
            train_size=self.config.get('train_split', 0.70),
            val_size=self.config.get('val_split', 0.15),
            test_size=self.config.get('test_split', 0.15),
            random_state=self.config.get('seed', 42)
        )
        
        # Step 6: Normalize features
        X_train, X_val, X_test = self.normalize_features(
            X_train, X_val, X_test,
            method=self.config.get('normalization', 'minmax')
        )
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETE")
        print("="*60)
        print("\nNote: Apply augmentation separately using utils/data_augmentation.py")
        print("      Augmentation should only be applied to the training set!")
        
        return {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'feature_names': self.feature_names,
            'class_names': self.class_names,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders
        }
    
    def save_preprocessed_data(self, data_dict, output_dir):
        """
        Save preprocessed data to files.
        
        Args:
            data_dict: Dictionary with preprocessed data
            output_dir: Output directory path
        """
        import os
        import joblib
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nSaving preprocessed data to {output_dir}...")
        
        # Save datasets
        np.save(f"{output_dir}/X_train.npy", data_dict['X_train'])
        np.save(f"{output_dir}/X_val.npy", data_dict['X_val'])
        np.save(f"{output_dir}/X_test.npy", data_dict['X_test'])
        np.save(f"{output_dir}/y_train.npy", data_dict['y_train'])
        np.save(f"{output_dir}/y_val.npy", data_dict['y_val'])
        np.save(f"{output_dir}/y_test.npy", data_dict['y_test'])
        
        # Save scaler and encoders
        joblib.dump(data_dict['scaler'], f"{output_dir}/scaler.pkl")
        joblib.dump(data_dict['label_encoders'], f"{output_dir}/label_encoders.pkl")
        
        # Save metadata
        metadata = {
            'feature_names': data_dict['feature_names'],
            'class_names': data_dict['class_names'],
            'num_features': len(data_dict['feature_names']),
            'num_classes': len(data_dict['class_names'])
        }
        joblib.dump(metadata, f"{output_dir}/metadata.pkl")
        
        print("  Saved all preprocessed data successfully")

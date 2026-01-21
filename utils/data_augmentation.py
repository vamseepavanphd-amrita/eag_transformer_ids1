"""
Hybrid ADASYN-CTGAN Data Augmentation for handling class imbalance
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

try:
    from ctgan import CTGAN
    from sdv.metadata import SingleTableMetadata
except ImportError:
    print("Warning: CTGAN not installed. Install with: pip install ctgan sdv")


class ADASYN:
    """
    Adaptive Synthetic Sampling (ADASYN) for imbalanced classification.
    
    Args:
        alpha (float): Oversampling ratio (0 < alpha <= 1)
        beta (float): Target balance ratio
        k_neighbors (int): Number of nearest neighbors
        random_state (int): Random seed
    """
    
    def __init__(self, alpha=0.8, beta=0.3, k_neighbors=5, random_state=42):
        self.alpha = alpha
        self.beta = beta
        self.k_neighbors = k_neighbors
        self.random_state = random_state
        np.random.seed(random_state)
    
    def fit_resample(self, X, y):
        """
        Generate synthetic samples using ADASYN.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target labels (n_samples,)
            
        Returns:
            X_resampled: Augmented feature matrix
            y_resampled: Augmented labels
        """
        X = np.array(X)
        y = np.array(y)
        
        # Get class distribution
        class_counts = Counter(y)
        classes = sorted(class_counts.keys())
        majority_class = max(class_counts, key=class_counts.get)
        n_majority = class_counts[majority_class]
        
        X_resampled = X.copy()
        y_resampled = y.copy()
        
        # Process each minority class
        for minority_class in classes:
            if minority_class == majority_class:
                continue
            
            n_minority = class_counts[minority_class]
            
            # Check if resampling is needed
            if n_minority >= self.beta * n_majority:
                continue
            
            # Get minority class samples
            minority_indices = np.where(y == minority_class)[0]
            X_minority = X[minority_indices]
            
            # Fit k-NN on all samples
            knn = NearestNeighbors(n_neighbors=self.k_neighbors + 1)
            knn.fit(X)
            
            # Calculate density for each minority sample
            densities = []
            for x_i in X_minority:
                neighbors_indices = knn.kneighbors([x_i], return_distance=False)[0][1:]
                neighbors_labels = y[neighbors_indices]
                # Density = ratio of majority class in neighbors
                density = np.sum(neighbors_labels == majority_class) / self.k_neighbors
                densities.append(density)
            
            # Normalize densities
            densities = np.array(densities)
            if densities.sum() > 0:
                densities = densities / densities.sum()
            else:
                densities = np.ones(len(densities)) / len(densities)
            
            # Calculate number of synthetic samples to generate
            n_synthetic = int(self.alpha * (self.beta * n_majority - n_minority))
            
            if n_synthetic <= 0:
                continue
            
            # Generate synthetic samples
            synthetic_samples = []
            for _ in range(n_synthetic):
                # Select a minority sample based on density
                idx = np.random.choice(len(X_minority), p=densities)
                x_i = X_minority[idx]
                
                # Find k nearest neighbors in minority class
                knn_minority = NearestNeighbors(n_neighbors=min(self.k_neighbors, len(X_minority)))
                knn_minority.fit(X_minority)
                neighbors_indices = knn_minority.kneighbors([x_i], return_distance=False)[0]
                
                # Randomly select a neighbor
                neighbor_idx = np.random.choice(neighbors_indices[1:] if len(neighbors_indices) > 1 else neighbors_indices)
                x_nn = X_minority[neighbor_idx]
                
                # Generate synthetic sample via interpolation
                lambda_val = np.random.random()
                x_syn = x_i + lambda_val * (x_nn - x_i)
                synthetic_samples.append(x_syn)
            
            # Add synthetic samples
            if synthetic_samples:
                synthetic_samples = np.array(synthetic_samples)
                X_resampled = np.vstack([X_resampled, synthetic_samples])
                y_resampled = np.hstack([y_resampled, 
                                        np.full(len(synthetic_samples), minority_class)])
        
        return X_resampled, y_resampled


class HybridADASYNCTGAN:
    """
    Hybrid ADASYN-CTGAN data augmentation pipeline.
    
    This combines:
    1. ADASYN for density-aware oversampling
    2. CTGAN for deep generative synthesis
    
    Args:
        alpha (float): ADASYN oversampling ratio
        beta (float): Target balance ratio
        k_neighbors (int): Number of nearest neighbors for ADASYN
        ctgan_epochs (int): CTGAN training epochs
        ctgan_batch_size (int): CTGAN batch size
        random_state (int): Random seed
    """
    
    def __init__(
        self,
        alpha=0.8,
        beta=0.3,
        k_neighbors=5,
        ctgan_epochs=300,
        ctgan_batch_size=500,
        random_state=42
    ):
        self.alpha = alpha
        self.beta = beta
        self.k_neighbors = k_neighbors
        self.ctgan_epochs = ctgan_epochs
        self.ctgan_batch_size = ctgan_batch_size
        self.random_state = random_state
        
        # Initialize ADASYN
        self.adasyn = ADASYN(
            alpha=alpha,
            beta=beta,
            k_neighbors=k_neighbors,
            random_state=random_state
        )
        
        self.ctgan = None
        self.feature_names = None
        
    def fit_resample(self, X, y, categorical_columns=None):
        """
        Apply hybrid ADASYN-CTGAN augmentation.
        
        Args:
            X: Feature matrix or DataFrame
            y: Target labels
            categorical_columns: List of categorical column names/indices
            
        Returns:
            X_balanced: Augmented feature matrix
            y_balanced: Augmented labels
        """
        print("Stage 1: Applying ADASYN...")
        
        # Convert to numpy if DataFrame
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X_array = X.values
        else:
            X_array = np.array(X)
            self.feature_names = [f"feature_{i}" for i in range(X_array.shape[1])]
        
        y_array = np.array(y)
        
        # Stage 1: ADASYN
        X_adasyn, y_adasyn = self.adasyn.fit_resample(X_array, y_array)
        
        print(f"  Original samples: {len(X_array)}")
        print(f"  After ADASYN: {len(X_adasyn)}")
        print(f"  Added {len(X_adasyn) - len(X_array)} samples")
        
        # Stage 2: CTGAN
        print("\nStage 2: Training CTGAN...")
        
        try:
            # Prepare data for CTGAN
            df_adasyn = pd.DataFrame(X_adasyn, columns=self.feature_names)
            df_adasyn['target'] = y_adasyn
            
            # Create metadata
            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(df_adasyn)
            
            # Initialize and train CTGAN
            self.ctgan = CTGAN(
                epochs=self.ctgan_epochs,
                batch_size=self.ctgan_batch_size,
                verbose=True
            )
            
            self.ctgan.fit(df_adasyn, discrete_columns=['target'])
            
            # Generate additional synthetic samples for minority classes
            class_counts = Counter(y_adasyn)
            majority_class = max(class_counts, key=class_counts.get)
            n_majority = class_counts[majority_class]
            
            synthetic_samples_list = []
            synthetic_labels_list = []
            
            for minority_class in class_counts.keys():
                if minority_class == majority_class:
                    continue
                
                n_minority = class_counts[minority_class]
                n_to_generate = int(0.5 * (self.beta * n_majority - n_minority))
                
                if n_to_generate > 0:
                    # Generate synthetic samples
                    conditions = {'target': minority_class}
                    synthetic_df = self.ctgan.sample(
                        n=n_to_generate,
                        conditions=conditions
                    )
                    
                    synthetic_samples = synthetic_df[self.feature_names].values
                    synthetic_labels = synthetic_df['target'].values
                    
                    synthetic_samples_list.append(synthetic_samples)
                    synthetic_labels_list.append(synthetic_labels)
                    
                    print(f"  Generated {n_to_generate} samples for class {minority_class}")
            
            # Combine all samples
            if synthetic_samples_list:
                X_synthetic = np.vstack(synthetic_samples_list)
                y_synthetic = np.hstack(synthetic_labels_list)
                
                X_balanced = np.vstack([X_adasyn, X_synthetic])
                y_balanced = np.hstack([y_adasyn, y_synthetic])
            else:
                X_balanced = X_adasyn
                y_balanced = y_adasyn
            
            print(f"\nFinal dataset size: {len(X_balanced)}")
            print(f"Total synthetic samples added: {len(X_balanced) - len(X_array)}")
            
            # Print class distribution
            print("\nFinal class distribution:")
            final_counts = Counter(y_balanced)
            for cls in sorted(final_counts.keys()):
                print(f"  Class {cls}: {final_counts[cls]} samples")
            
            return X_balanced, y_balanced
            
        except Exception as e:
            print(f"Warning: CTGAN failed ({str(e)}). Returning ADASYN results only.")
            return X_adasyn, y_adasyn


# Wrapper functions for easy use
def apply_adasyn(X, y, alpha=0.8, beta=0.3, k_neighbors=5):
    """Apply ADASYN augmentation."""
    adasyn = ADASYN(alpha=alpha, beta=beta, k_neighbors=k_neighbors)
    return adasyn.fit_resample(X, y)


def apply_hybrid_augmentation(X, y, alpha=0.8, beta=0.3, k_neighbors=5, 
                              ctgan_epochs=300, ctgan_batch_size=500):
    """Apply hybrid ADASYN-CTGAN augmentation."""
    augmenter = HybridADASYNCTGAN(
        alpha=alpha,
        beta=beta,
        k_neighbors=k_neighbors,
        ctgan_epochs=ctgan_epochs,
        ctgan_batch_size=ctgan_batch_size
    )
    return augmenter.fit_resample(X, y)

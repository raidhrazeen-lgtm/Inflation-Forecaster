"""
Model interpretability tools
Includes permutation importance for feature importance analysis
"""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


def compute_permutation_importance(model,
                                   X_test: np.ndarray,
                                   y_test: np.ndarray,
                                   feature_names: list,
                                   n_repeats: int = 10,
                                   random_state: int = 42,
                                   scoring: str = 'neg_mean_squared_error') -> pd.DataFrame:
    """
    Compute permutation importance for MLP model features
    
    Permutation importance measures how much model performance decreases
    when a feature's values are randomly shuffled. Higher decrease = more important feature.
    
    This helps understand which macro predictors are most influential for CPI forecasting.
    
    Args:
        model: Trained Keras/TensorFlow model (or sklearn-compatible model)
        X_test: Test features array, shape (n_samples, n_features)
        y_test: Test targets array, shape (n_samples,)
        feature_names: List of feature names (must match X_test columns)
        n_repeats: Number of times to permute each feature (default: 10)
        random_state: Random seed for reproducibility (default: 42)
        scoring: Scoring function ('neg_mean_squared_error' or 'neg_mean_absolute_error')
    
    Returns:
        DataFrame with columns:
            - 'feature': Feature name
            - 'importance_mean': Mean importance score across permutations
            - 'importance_std': Standard deviation of importance scores
            - Sorted by importance_mean (descending)
    
    Interpretation:
        - Higher importance_mean = more important feature
        - Importance is the drop in model performance when feature is permuted
        - Negative values mean permuting actually improves performance (rare)
    """
    if len(feature_names) != X_test.shape[1]:
        raise ValueError(f"Number of feature names ({len(feature_names)}) doesn't match X_test shape ({X_test.shape[1]})")
    
    # Create a wrapper function for sklearn compatibility
    def model_predict_wrapper(X):
        """Wrapper to make Keras model compatible with sklearn permutation_importance"""
        predictions = model.predict(X, verbose=0)
        # Handle different output shapes
        if len(predictions.shape) > 1 and predictions.shape[1] == 1:
            return predictions.flatten()
        return predictions
    
    # Define scoring function
    if scoring == 'neg_mean_squared_error':
        def score_func(y_true, y_pred):
            return -mean_squared_error(y_true, y_pred)
    elif scoring == 'neg_mean_absolute_error':
        def score_func(y_true, y_pred):
            return -mean_absolute_error(y_true, y_pred)
    else:
        raise ValueError(f"Unsupported scoring: {scoring}")
    
    # Compute baseline score
    baseline_pred = model_predict_wrapper(X_test)
    baseline_score = score_func(y_test, baseline_pred)
    
    print(f"Computing permutation importance (n_repeats={n_repeats})...")
    print(f"  Baseline score: {baseline_score:.4f}")
    
    # Compute permutation importance
    # For Keras models, we need to use a custom approach since sklearn's
    # permutation_importance expects sklearn-compatible models
    
    importance_scores = []
    
    for i, feature_name in enumerate(feature_names):
        feature_importances = []
        
        for repeat in range(n_repeats):
            # Create permuted version of X_test
            X_test_permuted = X_test.copy()
            
            # Shuffle only the i-th feature
            np.random.seed(random_state + repeat)
            permuted_indices = np.random.permutation(len(X_test))
            X_test_permuted[:, i] = X_test[permuted_indices, i]
            
            # Predict with permuted feature
            permuted_pred = model_predict_wrapper(X_test_permuted)
            permuted_score = score_func(y_test, permuted_pred)
            
            # Importance = drop in score (baseline - permuted)
            importance = baseline_score - permuted_score
            feature_importances.append(importance)
        
        importance_scores.append({
            'feature': feature_name,
            'importance_mean': np.mean(feature_importances),
            'importance_std': np.std(feature_importances)
        })
    
    # Convert to DataFrame and sort by importance
    importance_df = pd.DataFrame(importance_scores)
    importance_df = importance_df.sort_values('importance_mean', ascending=False).reset_index(drop=True)
    
    print(f"\n✓ Computed importance for {len(feature_names)} features")
    
    return importance_df


def get_top_features(importance_df: pd.DataFrame, top_n: int = 6) -> pd.DataFrame:
    """
    Get top N most important features
    
    Args:
        importance_df: DataFrame from compute_permutation_importance()
        top_n: Number of top features to return (default: 6)
    
    Returns:
        DataFrame with top N features, sorted by importance
    """
    return importance_df.head(top_n).copy()


if __name__ == "__main__":
    # Test permutation importance
    print("=" * 70)
    print("Testing Permutation Importance")
    print("=" * 70)
    print("\nNote: This requires a trained model to test.")
    print("Run from dashboard or with trained model for full functionality.")


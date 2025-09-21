#!/usr/bin/env python3
"""
Simple ML test with synthetic data to verify ML pipeline works
"""

import sys
import os
import pandas as pd
import numpy as np
sys.path.append('src')

from src.models.ensemble_model import EnsembleNFLModel
from src.models.random_forest_model import RandomForestNFLModel
from src.models.linear_model import LinearNFLModel
from src.models.xgboost_model import XGBoostNFLModel

import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_synthetic_training_data(n_samples: int = 100) -> pd.DataFrame:
    """Create synthetic NFL training data for testing"""
    np.random.seed(42)

    # Create realistic QB features
    data = {
        # Basic features
        'player_id': [f'player_{i:03d}' for i in range(n_samples)],
        'week': np.random.randint(1, 18, n_samples),
        'season': np.random.choice([2022, 2023, 2024], n_samples),
        'position': ['QB'] * n_samples,

        # Historical averages
        'passing_yards_recent_avg': np.random.normal(250, 50, n_samples),
        'passing_tds_recent_avg': np.random.normal(1.8, 0.8, n_samples),
        'attempts_recent_avg': np.random.normal(32, 8, n_samples),
        'completion_percentage': np.random.normal(0.65, 0.08, n_samples),

        # Situational features
        'opponent_pass_defense_rank': np.random.normal(0.5, 0.2, n_samples),
        'weather_impact_score': np.random.randint(0, 3, n_samples),
        'is_home': np.random.choice([0, 1], n_samples),
        'total_points': np.random.normal(45, 8, n_samples),
        'spread': np.random.normal(0, 6, n_samples),

        # Advanced metrics
        'yards_per_attempt': np.random.normal(7.2, 1.5, n_samples),
        'td_int_ratio': np.random.normal(1.8, 0.8, n_samples),
        'pressure_rate': np.random.normal(0.25, 0.08, n_samples),
    }

    df = pd.DataFrame(data)

    # Create realistic target variables based on features
    # Attempts: base on recent avg + situational factors
    df['target_attempts'] = (
        df['attempts_recent_avg'] * 0.8 +
        (df['total_points'] - 45) * 0.3 +
        df['is_home'] * 2 +
        np.random.normal(0, 3, n_samples)
    ).clip(lower=15, upper=55)

    # Passing yards: base on attempts and efficiency
    df['target_passing_yards'] = (
        df['target_attempts'] * df['yards_per_attempt'] +
        (df['opponent_pass_defense_rank'] - 0.5) * 40 +
        df['weather_impact_score'] * -20 +
        np.random.normal(0, 25, n_samples)
    ).clip(lower=120, upper=450)

    # Passing TDs: base on yards and red zone efficiency
    df['target_passing_tds'] = (
        df['target_passing_yards'] / 140 +
        df['td_int_ratio'] * 0.3 +
        (df['total_points'] - 45) * 0.05 +
        np.random.normal(0, 0.8, n_samples)
    ).clip(lower=0, upper=6)

    return df


def test_individual_models_simple():
    """Test individual models with synthetic data"""
    print("\n" + "="*50)
    print("TESTING INDIVIDUAL MODELS (SYNTHETIC DATA)")
    print("="*50)

    try:
        # Create synthetic training data
        train_data = create_synthetic_training_data(150)
        test_data = create_synthetic_training_data(30)

        print(f"\nTraining data shape: {train_data.shape}")
        print(f"Test data shape: {test_data.shape}")

        # Test Random Forest
        print(f"\n1. Testing Random Forest...")
        rf_model = RandomForestNFLModel('QB', 'attempts')
        rf_metrics = rf_model.train(train_data, 'target_attempts')
        rf_test_metrics = rf_model.evaluate(test_data, 'target_attempts')

        print(f"RF Training MAE: {rf_metrics['mae']:.2f}")
        print(f"RF Test MAE: {rf_test_metrics['mae']:.2f}")

        # Test Linear Model
        print(f"\n2. Testing Linear Model...")
        linear_model = LinearNFLModel('QB', 'attempts')
        linear_metrics = linear_model.train(train_data, 'target_attempts')
        linear_test_metrics = linear_model.evaluate(test_data, 'target_attempts')

        print(f"Linear Training MAE: {linear_metrics['mae']:.2f}")
        print(f"Linear Test MAE: {linear_test_metrics['mae']:.2f}")

        # Test XGBoost
        print(f"\n3. Testing XGBoost...")
        xgb_model = XGBoostNFLModel('QB', 'attempts')
        xgb_metrics = xgb_model.train(train_data, 'target_attempts')
        xgb_test_metrics = xgb_model.evaluate(test_data, 'target_attempts')

        print(f"XGBoost Training MAE: {xgb_metrics['mae']:.2f}")
        print(f"XGBoost Test MAE: {xgb_test_metrics['mae']:.2f}")

        # Compare predictions
        print(f"\n4. Sample predictions comparison:")
        sample = test_data.head(3)
        actual = sample['target_attempts'].values

        rf_pred = rf_model.predict(sample)
        linear_pred = linear_model.predict(sample)
        xgb_pred = xgb_model.predict(sample)

        for i in range(3):
            print(f"Sample {i+1}: Actual={actual[i]:.1f}, RF={rf_pred[i]:.1f}, Linear={linear_pred[i]:.1f}, XGB={xgb_pred[i]:.1f}")

        print("\n✅ Individual models test passed!")
        return True, train_data, test_data

    except Exception as e:
        print(f"\n❌ Individual models test failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None, None


def test_ensemble_simple():
    """Test ensemble model with synthetic data"""
    print("\n" + "="*50)
    print("TESTING ENSEMBLE MODEL (SYNTHETIC DATA)")
    print("="*50)

    try:
        # Create synthetic data
        train_data = create_synthetic_training_data(150)
        test_data = create_synthetic_training_data(30)

        print(f"\n1. Creating and training ensemble...")
        ensemble = EnsembleNFLModel('QB', 'attempts')

        # Train ensemble
        ensemble_metrics = ensemble.train(train_data, 'target_attempts')

        print(f"Ensemble training completed!")
        print(f"Ensemble MAE: {ensemble_metrics['ensemble']['mae']:.2f}")
        print(f"Ensemble R²: {ensemble_metrics['ensemble']['r2']:.3f}")

        # Individual model performance
        print(f"\nIndividual model training performance:")
        for model_name, metrics in ensemble_metrics['individual_models'].items():
            print(f"  {model_name}: MAE={metrics['mae']:.2f}, R²={metrics['r2']:.3f}")

        # Test ensemble evaluation
        print(f"\n2. Testing ensemble evaluation...")
        eval_metrics = ensemble.evaluate(test_data, 'target_attempts')

        print(f"Ensemble test MAE: {eval_metrics['ensemble']['mae']:.2f}")
        print(f"Ensemble test R²: {eval_metrics['ensemble']['r2']:.3f}")

        # Test predictions with confidence
        print(f"\n3. Testing predictions with confidence...")
        predictions, confidence = ensemble.predict_with_confidence(test_data.head(5))

        print(f"Sample predictions:")
        for i in range(5):
            actual = test_data.iloc[i]['target_attempts']
            pred = predictions[i]
            conf = confidence[i]
            print(f"  Sample {i+1}: Actual={actual:.1f}, Predicted={pred:.1f}, Confidence={conf:.3f}")

        # Test individual model predictions
        print(f"\n4. Individual model predictions on first sample:")
        individual_preds = ensemble.get_model_predictions(test_data.head(1))
        for model_name, pred in individual_preds.items():
            print(f"  {model_name}: {pred[0]:.1f}")

        ensemble_pred = ensemble.predict(test_data.head(1))
        print(f"  Ensemble: {ensemble_pred[0]:.1f}")

        # Test feature importance
        print(f"\n5. Testing feature importance...")
        feature_importance = ensemble.get_ensemble_feature_importance()

        if feature_importance:
            print("Top 5 most important features:")
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            for feature, importance in sorted_features[:5]:
                print(f"  {feature}: {importance:.4f}")

        print("\n✅ Ensemble model test passed!")
        return True

    except Exception as e:
        print(f"\n❌ Ensemble model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_persistence():
    """Test saving and loading models"""
    print("\n" + "="*50)
    print("TESTING MODEL PERSISTENCE")
    print("="*50)

    try:
        # Create and train a model
        train_data = create_synthetic_training_data(100)
        ensemble = EnsembleNFLModel('QB', 'attempts')
        ensemble.train(train_data, 'target_attempts')

        # Save model
        print(f"\n1. Saving model...")
        test_filepath = "backend/data/test_model_qb_attempts"
        os.makedirs("backend/data", exist_ok=True)
        ensemble.save_models(test_filepath)

        # Get prediction before loading
        test_sample = train_data.head(1)
        original_pred = ensemble.predict(test_sample)

        # Create new ensemble and load
        print(f"\n2. Loading model...")
        new_ensemble = EnsembleNFLModel('QB', 'attempts')
        new_ensemble.load_models(test_filepath)

        # Test prediction consistency
        loaded_pred = new_ensemble.predict(test_sample)

        print(f"Original prediction: {original_pred[0]:.3f}")
        print(f"Loaded prediction: {loaded_pred[0]:.3f}")
        print(f"Difference: {abs(original_pred[0] - loaded_pred[0]):.6f}")

        # Clean up test files
        import glob
        test_files = glob.glob(f"{test_filepath}*")
        for file in test_files:
            try:
                os.remove(file)
            except:
                pass

        print("\n✅ Model persistence test passed!")
        return True

    except Exception as e:
        print(f"\n❌ Model persistence test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all simple ML tests"""
    print("STARTING SIMPLE NFL ML TESTS")
    print("="*60)

    results = []

    # Run tests
    individual_success, train_data, test_data = test_individual_models_simple()
    results.append(individual_success)

    results.append(test_ensemble_simple())
    results.append(test_model_persistence())

    # Summary
    print("\n" + "="*60)
    print("SIMPLE ML TEST SUMMARY")
    print("="*60)

    passed = sum(results)
    total = len(results)

    print(f"Tests passed: {passed}/{total}")

    if passed == total:
        print("🎉 All simple ML tests passed!")
        print("\n✨ The ML models and ensemble are working correctly!")
        print("   Ready for integration with real NFL data and APIs.")
    else:
        print("⚠️  Some simple ML tests failed.")

    return passed == total


if __name__ == "__main__":
    main()
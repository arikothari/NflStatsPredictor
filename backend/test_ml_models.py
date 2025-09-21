#!/usr/bin/env python3
"""
Test script for NFL ML models and ensemble
"""

import sys
import os
import pandas as pd
import numpy as np
sys.path.append('src')

from src.models.model_manager import NFLModelManager
from src.data.data_pipeline import DataPipeline
from src.features.feature_factory import FeatureEngineering

import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_model_creation():
    """Test model initialization"""
    print("\n" + "="*50)
    print("TESTING MODEL CREATION")
    print("="*50)

    try:
        manager = NFLModelManager()

        print(f"\n1. Model manager created successfully")
        print(f"Models directory: {manager.models_dir}")

        # Check model structure
        for position, position_models in manager.models.items():
            print(f"\n{position} models:")
            for target_stat, model in position_models.items():
                print(f"  - {target_stat}: {model.get_model_name() if hasattr(model, 'get_model_name') else 'Ensemble'}")

        model_status = manager.get_model_status()
        print(f"\nModel Status:")
        print(f"  Total models: {model_status['total_models']}")
        print(f"  Trained models: {model_status['trained_models']}")

        print("\n✅ Model creation test passed!")
        return True

    except Exception as e:
        print(f"\n❌ Model creation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_feature_creation_for_training():
    """Test creating features for model training"""
    print("\n" + "="*50)
    print("TESTING FEATURE CREATION FOR TRAINING")
    print("="*50)

    try:
        # Create sample training data
        pipeline = DataPipeline()
        data = pipeline.collect_current_week_data()

        # Fix data structure
        if 'recent_stats' in data:
            data['weekly_stats'] = data['recent_stats']

        feature_eng = FeatureEngineering()

        print(f"\n1. Creating features for QB training...")

        # Get QB players
        weekly_stats = data.get('weekly_stats', pd.DataFrame())
        if not weekly_stats.empty:
            qb_players = weekly_stats[weekly_stats['position'] == 'QB']['player_id'].unique()

            if len(qb_players) > 0:
                # Create features for first QB
                test_player_id = qb_players[0]

                features_df = feature_eng.create_features(
                    data=data,
                    player_id=test_player_id,
                    position='QB',
                    week=4,
                    season=2024
                )

                print(f"Features created: {not features_df.empty}")
                print(f"Feature shape: {features_df.shape if not features_df.empty else 'N/A'}")

                if not features_df.empty:
                    # Add sample target values for testing
                    features_df['target_attempts'] = 35.0
                    features_df['target_passing_yards'] = 275.0
                    features_df['target_passing_tds'] = 2.0

                    print(f"Sample training data created with targets")
                    return features_df

        print("No features created")
        return pd.DataFrame()

    except Exception as e:
        print(f"\n❌ Feature creation test failed: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()


def test_individual_model_training():
    """Test training individual models"""
    print("\n" + "="*50)
    print("TESTING INDIVIDUAL MODEL TRAINING")
    print("="*50)

    # Create sample training data
    sample_features = test_feature_creation_for_training()

    if sample_features.empty:
        print("No training data available, skipping model training test")
        return False

    try:
        from src.models.random_forest_model import RandomForestNFLModel
        from src.models.linear_model import LinearNFLModel
        from src.models.xgboost_model import XGBoostNFLModel

        print(f"\n1. Testing Random Forest model...")
        rf_model = RandomForestNFLModel('QB', 'attempts')
        rf_metrics = rf_model.train(sample_features, 'target_attempts')
        print(f"Random Forest MAE: {rf_metrics['mae']:.3f}")

        print(f"\n2. Testing Linear model...")
        linear_model = LinearNFLModel('QB', 'attempts')
        linear_metrics = linear_model.train(sample_features, 'target_attempts')
        print(f"Linear MAE: {linear_metrics['mae']:.3f}")

        print(f"\n3. Testing XGBoost model...")
        xgb_model = XGBoostNFLModel('QB', 'attempts')
        xgb_metrics = xgb_model.train(sample_features, 'target_attempts')
        print(f"XGBoost MAE: {xgb_metrics['mae']:.3f}")

        # Test predictions
        print(f"\n4. Testing predictions...")
        rf_pred = rf_model.predict(sample_features)
        linear_pred = linear_model.predict(sample_features)
        xgb_pred = xgb_model.predict(sample_features)

        print(f"Random Forest prediction: {rf_pred[0]:.1f}")
        print(f"Linear prediction: {linear_pred[0]:.1f}")
        print(f"XGBoost prediction: {xgb_pred[0]:.1f}")

        print("\n✅ Individual model training test passed!")
        return True

    except Exception as e:
        print(f"\n❌ Individual model training test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_ensemble_model():
    """Test ensemble model training and prediction"""
    print("\n" + "="*50)
    print("TESTING ENSEMBLE MODEL")
    print("="*50)

    # Create sample training data
    sample_features = test_feature_creation_for_training()

    if sample_features.empty:
        print("No training data available, skipping ensemble test")
        return False

    try:
        from src.models.ensemble_model import EnsembleNFLModel

        print(f"\n1. Creating ensemble model...")
        ensemble = EnsembleNFLModel('QB', 'attempts')

        print(f"2. Training ensemble...")
        ensemble_metrics = ensemble.train(sample_features, 'target_attempts')

        print(f"Ensemble training metrics:")
        print(f"  MAE: {ensemble_metrics['ensemble']['mae']:.3f}")
        print(f"  R²: {ensemble_metrics['ensemble']['r2']:.3f}")

        print(f"\n3. Testing ensemble predictions...")
        ensemble_pred, confidence = ensemble.predict_with_confidence(sample_features)

        print(f"Ensemble prediction: {ensemble_pred[0]:.1f}")
        print(f"Confidence: {confidence[0]:.3f}")

        # Test individual model predictions
        individual_preds = ensemble.get_model_predictions(sample_features)
        print(f"\nIndividual model predictions:")
        for model_name, pred in individual_preds.items():
            print(f"  {model_name}: {pred[0]:.1f}")

        # Test feature importance
        feature_importance = ensemble.get_ensemble_feature_importance()
        if feature_importance:
            print(f"\nTop 5 feature importances:")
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


def test_model_manager():
    """Test the model manager"""
    print("\n" + "="*50)
    print("TESTING MODEL MANAGER")
    print("="*50)

    try:
        print(f"\n1. Creating model manager...")
        manager = NFLModelManager()

        print(f"2. Getting model status...")
        status = manager.get_model_status()
        print(f"Total models defined: {status['total_models']}")
        print(f"Trained models: {status['trained_models']}")

        # Test with simple synthetic data if no real training data
        print(f"\n3. Testing prediction (may fail without trained models)...")
        try:
            # This will likely fail since we haven't trained models yet
            prediction = manager.predict_player(
                player_id='00-0023459',
                position='QB',
                week=4,
                season=2024
            )
            print(f"Prediction successful: {prediction['player_id']}")

        except Exception as e:
            print(f"Prediction failed (expected): {e}")

        print("\n✅ Model manager test passed!")
        return True

    except Exception as e:
        print(f"\n❌ Model manager test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all ML model tests"""
    print("STARTING NFL ML MODEL TESTS")
    print("="*60)

    results = []

    # Run individual tests
    results.append(test_model_creation())
    results.append(test_individual_model_training())
    results.append(test_ensemble_model())
    results.append(test_model_manager())

    # Summary
    print("\n" + "="*60)
    print("ML MODEL TEST SUMMARY")
    print("="*60)

    passed = sum(results)
    total = len(results)

    print(f"Tests passed: {passed}/{total}")

    if passed == total:
        print("🎉 All ML model tests passed!")
    else:
        print("⚠️  Some ML model tests failed. Check the output above for details.")

    return passed == total


if __name__ == "__main__":
    main()
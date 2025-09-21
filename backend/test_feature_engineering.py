#!/usr/bin/env python3
"""
Test script for NFL feature engineering modules
"""

import sys
import os
import pandas as pd
sys.path.append('src')

from src.features.feature_factory import FeatureEngineering
from src.data.data_pipeline import DataPipeline

import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_qb_features():
    """Test QB feature engineering"""
    print("\n" + "="*50)
    print("TESTING QB FEATURE ENGINEERING")
    print("="*50)

    try:
        # Initialize feature engineering
        feature_eng = FeatureEngineering()

        # Get some test data
        pipeline = DataPipeline()
        current_data = pipeline.collect_current_week_data()

        # Fix data structure for feature engineering
        if 'recent_stats' in current_data:
            current_data['weekly_stats'] = current_data['recent_stats']

        # Test with Josh Allen (QB)
        print("\n1. Testing QB feature creation...")
        josh_allen_id = "00-0034857"  # From our earlier tests

        qb_features = feature_eng.create_features(
            data=current_data,
            player_id=josh_allen_id,
            position='QB',
            week=4,
            season=2024
        )

        if not qb_features.empty:
            print(f"Created {len(qb_features.columns)} QB features")
            print(f"Features shape: {qb_features.shape}")

            # Show some key features
            key_features = [col for col in qb_features.columns if any(x in col for x in
                          ['passing_yards', 'attempts', 'completion', 'weather', 'opponent'])]

            if key_features:
                print(f"\nKey QB features found:")
                for feature in key_features[:10]:  # Show first 10
                    value = qb_features[feature].iloc[0] if not pd.isna(qb_features[feature].iloc[0]) else 'N/A'
                    print(f"  {feature}: {value}")

            # Test target columns
            target_cols = feature_eng.get_target_columns('QB')
            print(f"\nQB target columns: {target_cols}")

        else:
            print("No QB features created")

        print("\n✅ QB feature engineering test completed!")
        return True

    except Exception as e:
        print(f"\n❌ QB feature engineering test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_rb_features():
    """Test RB feature engineering"""
    print("\n" + "="*50)
    print("TESTING RB FEATURE ENGINEERING")
    print("="*50)

    try:
        feature_eng = FeatureEngineering()
        pipeline = DataPipeline()
        current_data = pipeline.collect_current_week_data()

        # Fix data structure for feature engineering
        if 'recent_stats' in current_data:
            current_data['weekly_stats'] = current_data['recent_stats']

        # Find an RB player
        weekly_stats = current_data.get('weekly_stats', pd.DataFrame())
        if not weekly_stats.empty:
            rb_players = weekly_stats[weekly_stats['position'] == 'RB']['player_id'].unique()

            if len(rb_players) > 0:
                test_rb_id = rb_players[0]
                print(f"\n1. Testing RB features with player ID: {test_rb_id}")

                rb_features = feature_eng.create_features(
                    data=current_data,
                    player_id=test_rb_id,
                    position='RB',
                    week=4,
                    season=2024
                )

                if not rb_features.empty:
                    print(f"Created {len(rb_features.columns)} RB features")

                    # Show some key features
                    key_features = [col for col in rb_features.columns if any(x in col for x in
                                  ['rushing', 'carries', 'share', 'backfield', 'weather'])]

                    if key_features:
                        print(f"\nKey RB features found:")
                        for feature in key_features[:10]:
                            value = rb_features[feature].iloc[0] if not pd.isna(rb_features[feature].iloc[0]) else 'N/A'
                            print(f"  {feature}: {value}")

                    target_cols = feature_eng.get_target_columns('RB')
                    print(f"\nRB target columns: {target_cols}")

                else:
                    print("No RB features created")
            else:
                print("No RB players found in current data")

        print("\n✅ RB feature engineering test completed!")
        return True

    except Exception as e:
        print(f"\n❌ RB feature engineering test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_wr_features():
    """Test WR feature engineering"""
    print("\n" + "="*50)
    print("TESTING WR FEATURE ENGINEERING")
    print("="*50)

    try:
        feature_eng = FeatureEngineering()
        pipeline = DataPipeline()
        current_data = pipeline.collect_current_week_data()

        # Fix data structure for feature engineering
        if 'recent_stats' in current_data:
            current_data['weekly_stats'] = current_data['recent_stats']

        # Find a WR player
        weekly_stats = current_data.get('weekly_stats', pd.DataFrame())
        if not weekly_stats.empty:
            wr_players = weekly_stats[weekly_stats['position'] == 'WR']['player_id'].unique()

            if len(wr_players) > 0:
                test_wr_id = wr_players[0]
                print(f"\n1. Testing WR features with player ID: {test_wr_id}")

                wr_features = feature_eng.create_features(
                    data=current_data,
                    player_id=test_wr_id,
                    position='WR',
                    week=4,
                    season=2024
                )

                if not wr_features.empty:
                    print(f"Created {len(wr_features.columns)} WR features")

                    # Show some key features
                    key_features = [col for col in wr_features.columns if any(x in col for x in
                                  ['targets', 'receiving', 'share', 'qb_', 'coverage'])]

                    if key_features:
                        print(f"\nKey WR features found:")
                        for feature in key_features[:10]:
                            value = wr_features[feature].iloc[0] if not pd.isna(wr_features[feature].iloc[0]) else 'N/A'
                            print(f"  {feature}: {value}")

                    target_cols = feature_eng.get_target_columns('WR')
                    print(f"\nWR target columns: {target_cols}")

                else:
                    print("No WR features created")
            else:
                print("No WR players found in current data")

        print("\n✅ WR feature engineering test completed!")
        return True

    except Exception as e:
        print(f"\n❌ WR feature engineering test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_batch_features():
    """Test batch feature creation"""
    print("\n" + "="*50)
    print("TESTING BATCH FEATURE CREATION")
    print("="*50)

    try:
        feature_eng = FeatureEngineering()
        pipeline = DataPipeline()
        current_data = pipeline.collect_current_week_data()

        # Fix data structure for feature engineering
        if 'recent_stats' in current_data:
            current_data['weekly_stats'] = current_data['recent_stats']

        # Create a list of test players
        weekly_stats = current_data.get('weekly_stats', pd.DataFrame())
        test_players = []

        if not weekly_stats.empty:
            # Get one player from each position
            for position in ['QB', 'RB', 'WR']:
                pos_players = weekly_stats[weekly_stats['position'] == position]['player_id'].unique()
                if len(pos_players) > 0:
                    test_players.append({
                        'player_id': pos_players[0],
                        'position': position
                    })

        if test_players:
            print(f"\n1. Testing batch feature creation for {len(test_players)} players...")

            batch_features = feature_eng.create_batch_features(
                data=current_data,
                players=test_players,
                week=4,
                season=2024
            )

            if not batch_features.empty:
                print(f"Created batch features with shape: {batch_features.shape}")
                print(f"Players in batch: {batch_features['player_id'].nunique()}")
                print(f"Positions: {batch_features['position'].unique()}")

                # Feature validation
                for position in batch_features['position'].unique():
                    pos_features = batch_features[batch_features['position'] == position]
                    is_valid = feature_eng.validate_features(pos_features, position)
                    print(f"  {position} features valid: {is_valid}")

            else:
                print("No batch features created")

        else:
            print("No test players found")

        print("\n✅ Batch feature engineering test completed!")
        return True

    except Exception as e:
        print(f"\n❌ Batch feature engineering test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_feature_stats():
    """Test feature statistics and validation"""
    print("\n" + "="*50)
    print("TESTING FEATURE STATISTICS")
    print("="*50)

    try:
        feature_eng = FeatureEngineering()
        pipeline = DataPipeline()
        current_data = pipeline.collect_current_week_data()

        # Fix data structure for feature engineering
        if 'recent_stats' in current_data:
            current_data['weekly_stats'] = current_data['recent_stats']

        # Test with QB features
        josh_allen_id = "00-0034857"
        qb_features = feature_eng.create_features(
            data=current_data,
            player_id=josh_allen_id,
            position='QB',
            week=4,
            season=2024
        )

        if not qb_features.empty:
            print("\n1. Testing feature statistics...")

            # Get feature stats
            stats = feature_eng.get_feature_stats(qb_features)
            print(f"Feature statistics:")
            print(f"  Total features: {stats.get('num_features')}")
            print(f"  Numeric features: {stats.get('num_numeric_features')}")
            print(f"  Missing values: {stats.get('missing_values')}")

            # Test validation
            print(f"\n2. Testing feature validation...")
            is_valid = feature_eng.validate_features(qb_features, 'QB')
            print(f"QB features validation: {is_valid}")

            # Test feature importance
            print(f"\n3. Testing feature importance...")
            importance = feature_eng.get_feature_importance('QB')
            print(f"Top QB feature importance:")
            for feature, score in list(importance.items())[:5]:
                print(f"  {feature}: {score}")

        print("\n✅ Feature statistics test completed!")
        return True

    except Exception as e:
        print(f"\n❌ Feature statistics test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all feature engineering tests"""
    print("STARTING NFL FEATURE ENGINEERING TESTS")
    print("="*60)

    results = []

    # Run individual tests
    results.append(test_qb_features())
    results.append(test_rb_features())
    results.append(test_wr_features())
    results.append(test_batch_features())
    results.append(test_feature_stats())

    # Summary
    print("\n" + "="*60)
    print("FEATURE ENGINEERING TEST SUMMARY")
    print("="*60)

    passed = sum(results)
    total = len(results)

    print(f"Tests passed: {passed}/{total}")

    if passed == total:
        print("🎉 All feature engineering tests passed!")
    else:
        print("⚠️  Some feature engineering tests failed. Check the output above for details.")

    return passed == total


if __name__ == "__main__":
    main()
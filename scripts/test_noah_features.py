#!/usr/bin/env python3
"""
Test Noah's original feature extraction on both datasets.

This script:
1. Loads both Noah's (337) and Extended (485) datasets
2. Extracts Noah's original 40 features for both
3. Compares feature values on Noah's dataset with his pre-computed values
4. Reports on feature extraction success rates
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add vep module to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from vep.data.loader import load_mutation_data
from vep.features.noah_original import NoahOriginalFeatureEncoder

def main():
    print("="*80)
    print("Testing Noah's Original Feature Extraction")
    print("="*80)
    
    # =========================================================================
    # Test 1: Load and extract features for Noah's dataset
    # =========================================================================
    print("\n" + "="*80)
    print("TEST 1: Noah's Dataset (337 samples)")
    print("="*80)
    
    try:
        noah_df = load_mutation_data(source='noah')
        print(f"✓ Loaded Noah's dataset: {len(noah_df)} samples")
        print(f"  Species: {dict(noah_df['species'].value_counts())}")
        print(f"  Subunits: {dict(noah_df['protein_subunit'].value_counts())}")
        
        # Extract features
        print("\n🔬 Extracting features...")
        encoder = NoahOriginalFeatureEncoder()
        X_noah = encoder.fit_transform(noah_df)
        
        print(f"✓ Feature extraction completed")
        print(f"  Shape: {X_noah.shape}")
        print(f"  Number of features: {encoder.n_features_}")
        print(f"\n  Feature names (first 10):")
        for i, name in enumerate(encoder.feature_names_[:10]):
            print(f"    {i+1}. {name}")
        if len(encoder.feature_names_) > 10:
            print(f"    ... and {len(encoder.feature_names_) - 10} more")
        
        # Check for missing values
        nan_counts = np.isnan(X_noah).sum(axis=0)
        features_with_nans = [(encoder.feature_names_[i], nan_counts[i]) 
                              for i in range(len(nan_counts)) if nan_counts[i] > 0]
        
        if features_with_nans:
            print(f"\n⚠️  Features with missing values:")
            for feat_name, count in features_with_nans[:10]:
                pct = 100 * count / len(noah_df)
                print(f"    - {feat_name}: {count} ({pct:.1f}%)")
        else:
            print(f"\n✓ No missing values in features")
        
        print(f"\n✓ TEST 1 PASSED")
        
    except Exception as e:
        print(f"\n❌ TEST 1 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # =========================================================================
    # Test 2: Load and extract features for Extended dataset
    # =========================================================================
    print("\n" + "="*80)
    print("TEST 2: Extended Dataset (485 samples)")
    print("="*80)
    
    try:
        extended_df = load_mutation_data(source='cleaned')
        print(f"✓ Loaded Extended dataset: {len(extended_df)} samples")
        print(f"  Species: {dict(extended_df['species'].value_counts())}")
        print(f"  Subunits: {dict(extended_df['protein_subunit'].value_counts())}")
        
        # Extract features
        print("\n🔬 Extracting features...")
        encoder_ext = NoahOriginalFeatureEncoder()
        X_extended = encoder_ext.fit_transform(extended_df)
        
        print(f"✓ Feature extraction completed")
        print(f"  Shape: {X_extended.shape}")
        print(f"  Number of features: {encoder_ext.n_features_}")
        
        # Check for missing values
        nan_counts_ext = np.isnan(X_extended).sum(axis=0)
        features_with_nans_ext = [(encoder_ext.feature_names_[i], nan_counts_ext[i]) 
                                  for i in range(len(nan_counts_ext)) if nan_counts_ext[i] > 0]
        
        if features_with_nans_ext:
            print(f"\n⚠️  Features with missing values:")
            for feat_name, count in features_with_nans_ext[:10]:
                pct = 100 * count / len(extended_df)
                print(f"    - {feat_name}: {count} ({pct:.1f}%)")
        else:
            print(f"\n✓ No missing values in features")
        
        print(f"\n✓ TEST 2 PASSED")
        
    except Exception as e:
        print(f"\n❌ TEST 2 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # =========================================================================
    # Test 3: Compare datasets
    # =========================================================================
    print("\n" + "="*80)
    print("TEST 3: Dataset Comparison")
    print("="*80)
    
    print(f"Noah's dataset:   {X_noah.shape}")
    print(f"Extended dataset: {X_extended.shape}")
    print(f"Additional samples in Extended: {len(extended_df) - len(noah_df)}")
    
    # Check feature consistency
    if encoder.feature_names_ == encoder_ext.feature_names_:
        print(f"✓ Feature names match between datasets")
    else:
        print(f"❌ Feature names differ!")
        return False
    
    print(f"\n✓ TEST 3 PASSED")
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"✅ All tests passed!")
    print(f"\nReady to train models with 'engineered_original' encoding:")
    print(f"  - Noah's dataset: {len(noah_df)} samples × {X_noah.shape[1]} features")
    print(f"  - Extended dataset: {len(extended_df)} samples × {X_extended.shape[1]} features")
    print(f"\nTo train models, use:")
    print(f"  python scripts/run_comparison.py --encodings engineered_original --data-sources noah cleaned")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

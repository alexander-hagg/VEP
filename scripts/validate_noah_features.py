#!/usr/bin/env python3
"""
Validate Noah's Original Feature Extraction

This script tests Option C - full reproduction of Noah's feature extraction:
1. Use Noah's actual code to extract features on his 337-sample dataset
2. Compare extracted features with his pre-computed values (enriched_data.csv)
3. If validation passes, extract features for Extended (485) dataset
4. Report statistics and readiness for experiment integration

CRITICAL: This must pass before integrating into main experiment pipeline.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import warnings

# Add Noah's code to Python path
PROJECT_ROOT = Path(__file__).parent.parent
NOAH_CODE = PROJECT_ROOT / "archive" / "noah_thesis_code"
sys.path.insert(0, str(NOAH_CODE))

# Import Noah's feature extraction directly
from features.feature_extractor import FeatureExtractor
from utils.data_utils import load_data_resources, load_uniprot_sequences
from utils.feature_utils import build_wildtype_to_structure_maps


def load_noah_original_data():
    """Load Noah's pre-computed feature dataset."""
    enriched_file = NOAH_CODE / "data" / "processed" / "enriched_data.csv"
    df = pd.read_csv(enriched_file, sep=';')
    return df


def extract_features_using_noah_code(df_input):
    """
    Extract features using Noah's actual FeatureExtractor.
    
    Parameters
    ----------
    df_input : pd.DataFrame
        Input data with columns: species, protein_subunit, mutation_position,
        wildtype_aa, variant_aa, effect
    
    Returns
    -------
    pd.DataFrame
        DataFrame with all extracted features
    """
    # Use Noah's FeatureExtractor
    extractor = FeatureExtractor(keep_original_columns=True)
    df_with_features = extractor.fit_transform(df_input)
    return df_with_features


def compare_feature_values(df_extracted, df_reference, tolerance=1e-6):
    """
    Compare extracted features with Noah's reference values.
    
    Parameters
    ----------
    df_extracted : pd.DataFrame
        Newly extracted features
    df_reference : pd.DataFrame
        Noah's pre-computed reference features
    tolerance : float
        Numerical tolerance for float comparisons
    
    Returns
    -------
    dict
        Validation results with statistics
    """
    results = {
        'total_samples': len(df_reference),
        'total_features': 0,
        'perfect_matches': [],
        'close_matches': [],
        'mismatches': [],
        'missing_features': [],
    }
    
    # Get feature columns (exclude metadata)
    metadata_cols = ['species', 'protein_subunit', 'mutation_position', 
                     'wildtype_aa', 'variant_aa', 'effect']
    
    feature_cols = [col for col in df_reference.columns if col not in metadata_cols]
    results['total_features'] = len(feature_cols)
    
    print(f"\nComparing {len(feature_cols)} features across {len(df_reference)} samples...")
    
    for col in feature_cols:
        if col not in df_extracted.columns:
            results['missing_features'].append(col)
            print(f"  ❌ {col}: MISSING in extracted data")
            continue
        
        # Get values
        ref_vals = df_reference[col].values
        ext_vals = df_extracted[col].values
        
        # Handle NaN values
        ref_nan_mask = pd.isna(ref_vals)
        ext_nan_mask = pd.isna(ext_vals)
        
        # Check NaN pattern match
        if not np.array_equal(ref_nan_mask, ext_nan_mask):
            nan_diff = np.sum(ref_nan_mask != ext_nan_mask)
            results['mismatches'].append({
                'feature': col,
                'issue': 'NaN pattern mismatch',
                'diff_count': nan_diff
            })
            print(f"  ⚠️  {col}: NaN patterns differ ({nan_diff} samples)")
            continue
        
        # Compare non-NaN values
        valid_mask = ~ref_nan_mask
        if np.sum(valid_mask) == 0:
            continue  # All NaN, skip
        
        ref_valid = ref_vals[valid_mask]
        ext_valid = ext_vals[valid_mask]
        
        # Check for perfect match
        if np.array_equal(ref_valid, ext_valid):
            results['perfect_matches'].append(col)
            print(f"  ✅ {col}: PERFECT MATCH")
        # Check for close match (numeric tolerance)
        elif np.allclose(ref_valid, ext_valid, rtol=tolerance, atol=tolerance, equal_nan=True):
            max_diff = np.max(np.abs(ref_valid - ext_valid))
            results['close_matches'].append({
                'feature': col,
                'max_diff': max_diff
            })
            print(f"  ✓  {col}: CLOSE MATCH (max diff: {max_diff:.2e})")
        else:
            # Significant mismatch
            diff = np.abs(ref_valid - ext_valid)
            max_diff = np.max(diff)
            mean_diff = np.mean(diff)
            mismatch_count = np.sum(diff > tolerance)
            
            results['mismatches'].append({
                'feature': col,
                'max_diff': max_diff,
                'mean_diff': mean_diff,
                'mismatch_count': mismatch_count,
                'mismatch_pct': 100 * mismatch_count / len(diff)
            })
            print(f"  ❌ {col}: MISMATCH (max: {max_diff:.2e}, mean: {mean_diff:.2e}, "
                  f"{mismatch_count}/{len(diff)} samples differ)")
    
    return results


def main():
    print("="*80)
    print("VALIDATION: Noah's Original Feature Extraction (Option C)")
    print("="*80)
    print("\nThis test validates that we can reproduce Noah's exact features.")
    print("CRITICAL: Must pass before integration into main experiment.\n")
    
    # =========================================================================
    # Phase 1: Load Noah's reference data
    # =========================================================================
    print("="*80)
    print("PHASE 1: Load Reference Data")
    print("="*80)
    
    try:
        reference_df = load_noah_original_data()
        print(f"✓ Loaded Noah's reference features: {reference_df.shape}")
        print(f"  337 samples × 39 columns (6 metadata + 33 features)")
        
        # Show feature summary
        feature_cols = [col for col in reference_df.columns 
                       if col not in ['species', 'protein_subunit', 'mutation_position',
                                     'wildtype_aa', 'variant_aa', 'effect']]
        print(f"\n  Feature breakdown:")
        print(f"    - AA properties (wildtype): 8")
        print(f"    - AA properties (variant): 8")
        print(f"    - AA property changes: 8")
        print(f"    - Evolutionary (BLOSUM): 1")
        print(f"    - Positional (aligned_position): 1")
        print(f"    - Structural (PDB-derived): 7")
        print(f"    Total: {len(feature_cols)} features")
        
    except Exception as e:
        print(f"❌ PHASE 1 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # =========================================================================
    # Phase 2: Re-extract features using Noah's code
    # =========================================================================
    print("\n" + "="*80)
    print("PHASE 2: Re-extract Features Using Noah's Code")
    print("="*80)
    
    try:
        # Prepare input (only metadata columns needed)
        input_df = reference_df[['species', 'protein_subunit', 'mutation_position',
                                 'wildtype_aa', 'variant_aa', 'effect']].copy()
        
        print(f"\nExtracting features for {len(input_df)} samples...")
        print("(This may take 1-2 minutes due to PDB/DSSP calculations)")
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Suppress BioPython warnings
            extracted_df = extract_features_using_noah_code(input_df)
        
        print(f"✓ Feature extraction completed: {extracted_df.shape}")
        
    except Exception as e:
        print(f"❌ PHASE 2 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # =========================================================================
    # Phase 3: Validate against reference
    # =========================================================================
    print("\n" + "="*80)
    print("PHASE 3: Validate Extracted vs Reference Features")
    print("="*80)
    
    try:
        validation_results = compare_feature_values(extracted_df, reference_df)
        
        print("\n" + "-"*80)
        print("VALIDATION SUMMARY")
        print("-"*80)
        print(f"Total features tested: {validation_results['total_features']}")
        print(f"  ✅ Perfect matches: {len(validation_results['perfect_matches'])}")
        print(f"  ✓  Close matches: {len(validation_results['close_matches'])}")
        print(f"  ❌ Mismatches: {len(validation_results['mismatches'])}")
        print(f"  ⚠️  Missing: {len(validation_results['missing_features'])}")
        
        # Determine pass/fail
        success_rate = (len(validation_results['perfect_matches']) + 
                       len(validation_results['close_matches'])) / validation_results['total_features']
        
        print(f"\nSuccess rate: {100*success_rate:.1f}%")
        
        if validation_results['mismatches']:
            print("\n⚠️  Features with significant mismatches:")
            for mm in validation_results['mismatches'][:5]:
                print(f"  - {mm['feature']}: {mm['mismatch_pct']:.1f}% samples differ")
        
        # Pass criterion: >95% features match
        if success_rate >= 0.95:
            print("\n✅ PHASE 3 PASSED - Feature extraction validated!")
        else:
            print("\n❌ PHASE 3 FAILED - Too many mismatches")
            return False
        
    except Exception as e:
        print(f"❌ PHASE 3 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # =========================================================================
    # Phase 4: Extract for Extended dataset
    # =========================================================================
    print("\n" + "="*80)
    print("PHASE 4: Extract Features for Extended Dataset (485 samples)")
    print("="*80)
    
    try:
        # Load Extended dataset
        sys.path.insert(0, str(PROJECT_ROOT))
        from vep.data.loader import load_mutation_data
        
        extended_df = load_mutation_data(source='cleaned')
        print(f"✓ Loaded Extended dataset: {len(extended_df)} samples")
        
        # Extract features
        print(f"\nExtracting features for {len(extended_df)} samples...")
        print("(This may take 2-3 minutes)")
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            extended_features = extract_features_using_noah_code(extended_df)
        
        print(f"✓ Feature extraction completed: {extended_features.shape}")
        
        # Check for missing values
        feature_cols = [col for col in extended_features.columns 
                       if col not in ['species', 'protein_subunit', 'mutation_position',
                                     'wildtype_aa', 'variant_aa', 'effect']]
        
        nan_summary = {}
        for col in feature_cols:
            nan_count = extended_features[col].isna().sum()
            if nan_count > 0:
                nan_summary[col] = {
                    'count': nan_count,
                    'pct': 100 * nan_count / len(extended_features)
                }
        
        if nan_summary:
            print(f"\n⚠️  Features with missing values (will be imputed):")
            for feat, stats in list(nan_summary.items())[:10]:
                print(f"  - {feat}: {stats['count']} ({stats['pct']:.1f}%)")
        else:
            print(f"\n✅ No missing values in extracted features")
        
        print(f"\n✅ PHASE 4 PASSED - Extended dataset ready!")
        
    except Exception as e:
        print(f"❌ PHASE 4 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # =========================================================================
    # Final Summary
    # =========================================================================
    print("\n" + "="*80)
    print("FINAL VALIDATION RESULT")
    print("="*80)
    print("✅ ALL PHASES PASSED!")
    print(f"\nFeature extraction validated and ready for integration:")
    print(f"  • Noah's dataset (337): {validation_results['total_features']} features")
    print(f"  • Extended dataset (485): {len(feature_cols)} features")
    print(f"  • Validation success rate: {100*success_rate:.1f}%")
    
    print(f"\n📋 Next Steps:")
    print(f"  1. Integrate into vep/features/noah_original.py")
    print(f"  2. Add 'engineered_original' encoding to runner.py")
    print(f"  3. Run experiments: python scripts/run_comparison.py \\")
    print(f"       --encodings engineered_original \\")
    print(f"       --data-sources noah cleaned \\")
    print(f"       --models lightgbm random_forest")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

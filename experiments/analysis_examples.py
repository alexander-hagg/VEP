"""
Practical Examples: Analyzing Optimization Results

This script demonstrates common post-hoc analyses using the saved
detailed results from hyperparameter optimization.

Run after: python hyperparameter_optimization.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add experiments directory to path
sys.path.insert(0, os.path.dirname(__file__))
from analysis_helpers import *


# =============================================================================
# EXAMPLE 1: Model Comparison Across Encodings
# =============================================================================

def example_model_comparison():
    """Compare all models across different encodings."""
    
    print("="*80)
    print("EXAMPLE 1: Model Comparison")
    print("="*80)
    
    encodings = ['Ordinal', 'One-Hot', 'Full Sequence']
    models = ['Logistic Regression', 'SVM (RBF)', 'SVM (Linear)', 
              'Random Forest', 'LightGBM', 'KNN', 'Gaussian Process', 'Neural Network']
    
    comparison_results = []
    
    for encoding in encodings:
        print(f"\n{encoding} Encoding:")
        print("-" * 40)
        
        for model in models:
            try:
                agg = load_aggregated_results(encoding, model)
                mean_f1 = agg['mean_f1_macro']
                std_f1 = agg['std_f1_macro']
                
                print(f"  {model:<25} F1: {mean_f1:.4f} ± {std_f1:.4f}")
                
                comparison_results.append({
                    'Encoding': encoding,
                    'Model': model,
                    'Mean F1': mean_f1,
                    'Std F1': std_f1
                })
            except FileNotFoundError:
                print(f"  {model:<25} [Not optimized yet]")
    
    # Create comparison plot
    if comparison_results:
        df = pd.DataFrame(comparison_results)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Pivot for grouped bar chart
        pivot = df.pivot(index='Model', columns='Encoding', values='Mean F1')
        pivot.plot(kind='bar', ax=ax, rot=45, width=0.8)
        
        ax.set_ylabel('F1 Score')
        ax.set_xlabel('Model')
        ax.set_title('Model Performance Across Encodings')
        ax.legend(title='Encoding')
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random baseline')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=150)
        print("\nPlot saved: model_comparison.png")
        plt.show()


# =============================================================================
# EXAMPLE 2: Find and Analyze Difficult Samples
# =============================================================================

def example_difficult_samples():
    """Find samples that are hard to predict consistently."""
    
    print("\n" + "="*80)
    print("EXAMPLE 2: Difficult Samples Analysis")
    print("="*80)
    
    encoding = 'Ordinal'
    model = 'Logistic Regression'
    
    print(f"\nAnalyzing: {model} on {encoding} encoding")
    
    # Load predictions
    df = load_cv_results(encoding, model)
    
    # Analyze consistency
    consistency = analyze_prediction_consistency(encoding, model)
    
    print(f"\nTotal samples: {len(consistency)}")
    print(f"Perfect agreement (100%): {(consistency['prediction_agreement'] == 1.0).sum()}")
    print(f"Good agreement (≥80%): {(consistency['prediction_agreement'] >= 0.8).sum()}")
    print(f"Poor agreement (<60%): {(consistency['prediction_agreement'] < 0.6).sum()}")
    
    # Find most difficult samples
    difficult = find_difficult_samples(encoding, model, threshold=0.6)
    
    if len(difficult) > 0:
        print(f"\nMost difficult samples (agreement < 60%):")
        print(difficult[['sample_idx', 'true_label', 'most_common_prediction', 
                        'prediction_agreement', 'is_correct']].head(10))
        
        # Analyze class distribution of difficult samples
        print("\nClass distribution of difficult samples:")
        print(difficult['true_label'].value_counts())
        
        # Plot agreement distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(consistency['prediction_agreement'], bins=20, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Prediction Agreement Rate')
        ax.set_ylabel('Number of Samples')
        ax.set_title(f'{model} - {encoding}\nPrediction Agreement Distribution')
        ax.axvline(x=0.8, color='green', linestyle='--', label='Good threshold')
        ax.axvline(x=0.6, color='orange', linestyle='--', label='Difficult threshold')
        ax.legend()
        plt.tight_layout()
        plt.savefig('agreement_distribution.png', dpi=150)
        print("\nPlot saved: agreement_distribution.png")
        plt.show()


# =============================================================================
# EXAMPLE 3: Seed Stability Analysis
# =============================================================================

def example_seed_stability():
    """Analyze how stable predictions are across different random seeds."""
    
    print("\n" + "="*80)
    print("EXAMPLE 3: Seed Stability Analysis")
    print("="*80)
    
    encoding = 'Ordinal'
    all_models = ['Logistic Regression', 'SVM (RBF)', 'SVM (Linear)', 
                  'Random Forest', 'LightGBM', 'KNN', 'Gaussian Process', 'Neural Network']
    
    stability_results = []
    
    for model in all_models:
        try:
            agg = load_aggregated_results(encoding, model)
            
            seed_scores = [sr['mean_score'] for sr in agg['seed_results_summary']]
            
            stability_results.append({
                'Model': model,
                'Mean F1': np.mean(seed_scores),
                'Std F1': np.std(seed_scores),
                'Range': np.max(seed_scores) - np.min(seed_scores),
                'CV': np.std(seed_scores) / np.mean(seed_scores) if np.mean(seed_scores) > 0 else 0
            })
            
            print(f"\n{model}:")
            print(f"  Mean F1: {np.mean(seed_scores):.4f}")
            print(f"  Std F1:  {np.std(seed_scores):.4f}")
            print(f"  Range:   {np.max(seed_scores) - np.min(seed_scores):.4f}")
            print(f"  CV:      {stability_results[-1]['CV']:.4f}")
            
        except FileNotFoundError:
            print(f"\n{model}: [Not available]")
    
    # Plot stability comparison
    if stability_results:
        df = pd.DataFrame(stability_results)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Bar plot of CV
        ax1 = axes[0]
        ax1.bar(df['Model'], df['CV'], color='steelblue', alpha=0.7)
        ax1.set_ylabel('Coefficient of Variation')
        ax1.set_xlabel('Model')
        ax1.set_title('Seed Stability (Lower = More Stable)')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(axis='y', alpha=0.3)
        
        # Error bar plot
        ax2 = axes[1]
        ax2.errorbar(range(len(df)), df['Mean F1'], yerr=df['Std F1'],
                    fmt='o', capsize=5, capthick=2, markersize=8)
        ax2.set_xticks(range(len(df)))
        ax2.set_xticklabels(df['Model'], rotation=45, ha='right')
        ax2.set_ylabel('F1 Score')
        ax2.set_title('Mean F1 Score (± Std across seeds)')
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('seed_stability.png', dpi=150)
        print("\nPlot saved: seed_stability.png")
        plt.show()


# =============================================================================
# EXAMPLE 4: Per-Class Performance Analysis
# =============================================================================

def example_per_class_analysis():
    """Analyze performance on each class separately."""
    
    print("\n" + "="*80)
    print("EXAMPLE 4: Per-Class Performance")
    print("="*80)
    
    encoding = 'Ordinal'
    all_models = ['Logistic Regression', 'SVM (RBF)', 'SVM (Linear)', 
                  'Random Forest', 'LightGBM', 'KNN', 'Gaussian Process', 'Neural Network']
    class_names = ['Loss-of-function', 'No-net-effect', 'Gain-of-function']
    
    # Collect per-class metrics
    per_class_data = {class_name: [] for class_name in class_names}
    model_names = []
    
    for model in all_models:
        try:
            agg = load_aggregated_results(encoding, model)
            metrics = agg['per_class_metrics']
            
            model_names.append(model)
            
            for i, class_name in enumerate(class_names):
                per_class_data[class_name].append({
                    'Precision': metrics['precision'][i],
                    'Recall': metrics['recall'][i],
                    'F1': metrics['f1_score'][i],
                    'Support': metrics['support'][i]
                })
            
            print(f"\n{model}:")
            for i, class_name in enumerate(class_names):
                print(f"  {class_name}:")
                print(f"    Precision: {metrics['precision'][i]:.3f}")
                print(f"    Recall:    {metrics['recall'][i]:.3f}")
                print(f"    F1:        {metrics['f1_score'][i]:.3f}")
                print(f"    Support:   {metrics['support'][i]}")
                
        except FileNotFoundError:
            print(f"\n{model}: [Not available]")
    
    # Create heatmap of F1 scores
    if model_names:
        f1_matrix = np.array([[d['F1'] for d in per_class_data[cn]] for cn in class_names])
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(f1_matrix, annot=True, fmt='.3f', cmap='RdYlGn', vmin=0, vmax=1,
                   xticklabels=model_names, yticklabels=class_names, ax=ax)
        ax.set_title(f'{encoding} Encoding\nPer-Class F1 Scores')
        ax.set_xlabel('Model')
        ax.set_ylabel('Class')
        
        plt.tight_layout()
        plt.savefig('per_class_performance.png', dpi=150)
        print("\nPlot saved: per_class_performance.png")
        plt.show()


# =============================================================================
# EXAMPLE 5: Hyperparameter Importance
# =============================================================================

def example_hyperparameter_importance():
    """Analyze which hyperparameters matter most."""
    
    print("\n" + "="*80)
    print("EXAMPLE 5: Hyperparameter Importance")
    print("="*80)
    
    encoding = 'Ordinal'
    all_models = ['Logistic Regression', 'SVM (RBF)', 'SVM (Linear)', 
                  'Random Forest', 'LightGBM', 'KNN', 'Gaussian Process', 'Neural Network']
    
    for model in all_models:
        try:
            importance = get_hyperparameter_importance(encoding, model, top_n=10)
            
            print(f"\n{model} on {encoding} encoding:")
            print("\nTop 10 most important hyperparameters:")
            print(importance.to_string(index=False))
            
            # Plot importance
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(importance['parameter'], importance['importance'], color='steelblue', alpha=0.7)
            ax.set_xlabel('Importance')
            ax.set_ylabel('Hyperparameter')
            ax.set_title(f'{model} - {encoding}\nHyperparameter Importance')
            ax.invert_yaxis()
            ax.grid(axis='x', alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f'hyperparameter_importance_{model.replace(" ", "_")}.png', dpi=150)
            print(f"\nPlot saved: hyperparameter_importance_{model.replace(' ', '_')}.png")
            plt.show()
            
        except FileNotFoundError:
            print(f"\n{model} on {encoding}: [Not available]")
        except Exception as e:
            print(f"\n{model} on {encoding}: Error - {e}")


# =============================================================================
# EXAMPLE 6: Export Predictions for Custom Analysis
# =============================================================================

def example_export_predictions():
    """Export all predictions to CSV for custom analysis."""
    
    print("\n" + "="*80)
    print("EXAMPLE 6: Export Predictions")
    print("="*80)
    
    encoding = 'Ordinal'
    model = 'Logistic Regression'
    
    output_file = f"{encoding}_{model.replace(' ', '_')}_predictions.csv"
    
    try:
        export_predictions_to_csv(encoding, model, output_file)
        
        # Load and preview
        df = pd.read_csv(output_file)
        
        print(f"\nExported {len(df)} predictions")
        print("\nPreview:")
        print(df.head(10))
        
        print("\nSummary statistics:")
        print(f"  Seeds: {df['seed'].nunique()}")
        print(f"  Folds: {df['fold_idx'].nunique()}")
        print(f"  Samples: {df['sample_idx'].nunique()}")
        print(f"  Overall accuracy: {df['is_correct'].mean():.4f}")
        
    except FileNotFoundError:
        print(f"\n{model} on {encoding}: [Not available]")


# =============================================================================
# MAIN: Run All Examples
# =============================================================================

def main():
    """Run all example analyses."""
    
    print("\n" + "="*80)
    print("RUNNING ALL ANALYSIS EXAMPLES")
    print("="*80)
    print("\nMake sure you have run hyperparameter_optimization.py first!")
    print("These examples use the saved detailed results.")
    
    input("\nPress Enter to continue...")
    
    # Run examples
    try:
        example_model_comparison()
    except Exception as e:
        print(f"\nExample 1 failed: {e}")
    
    try:
        example_difficult_samples()
    except Exception as e:
        print(f"\nExample 2 failed: {e}")
    
    try:
        example_seed_stability()
    except Exception as e:
        print(f"\nExample 3 failed: {e}")
    
    try:
        example_per_class_analysis()
    except Exception as e:
        print(f"\nExample 4 failed: {e}")
    
    try:
        example_hyperparameter_importance()
    except Exception as e:
        print(f"\nExample 5 failed: {e}")
    
    try:
        example_export_predictions()
    except Exception as e:
        print(f"\nExample 6 failed: {e}")
    
    print("\n" + "="*80)
    print("ALL EXAMPLES COMPLETED")
    print("="*80)
    print("\nGenerated files:")
    print("  - model_comparison.png")
    print("  - agreement_distribution.png")
    print("  - seed_stability.png")
    print("  - per_class_performance.png")
    print("  - hyperparameter_importance.png")
    print("  - *_predictions.csv")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Logistic Regression Training Script
====================================
This script:
1. Loads the preprocessed training data
2. Trains a Logistic Regression model with class balancing
3. Evaluates performance with appropriate metrics
4. Saves the trained model for predictions
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_recall_fscore_support
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# CONFIGURATION
# ============================================================================

TRAINING_DATA = 'tweets_processed.csv'
MODEL_OUTPUT = 'logistic_model.pkl'

# Model parameters
MAX_ITER = 1000  # Maximum iterations for convergence
RANDOM_STATE = 42  # For reproducibility
CLASS_WEIGHT = 'balanced'  # Handle class imbalance automatically

# ============================================================================
# LOAD DATA
# ============================================================================

print("=" * 70)
print("LOGISTIC REGRESSION TRAINING")
print("=" * 70)

print("\n[1/5] Loading preprocessed data...")
df = pd.read_csv(TRAINING_DATA)
print(f"✓ Loaded {len(df)} samples")

# Separate features and labels
feature_cols = [col for col in df.columns if col.startswith('feature_')]
X = df[feature_cols].values
y = df['label'].values

print(f"✓ Features shape: {X.shape}")
print(f"✓ Labels shape: {y.shape}")

# Show class distribution
print("\n[2/5] Analyzing class distribution...")
unique, counts = np.unique(y, return_counts=True)
class_dist = dict(zip(unique, counts))

print("Class distribution:")
for label, count in class_dist.items():
    percentage = (count / len(y)) * 100
    print(f"  {label:10s}: {count:5d} ({percentage:5.1f}%)")

# Calculate class imbalance ratio
min_class_count = min(counts)
max_class_count = max(counts)
imbalance_ratio = max_class_count / min_class_count
print(f"\nClass imbalance ratio: {imbalance_ratio:.1f}:1")

if imbalance_ratio > 3:
    print("⚠️  WARNING: Significant class imbalance detected!")
    print("   Using 'balanced' class weights to compensate.")

# ============================================================================
# UNDERSTANDING CLASS IMBALANCE SOLUTIONS
# ============================================================================

print("\n" + "=" * 70)
print("ABOUT CLASS IMBALANCE")
print("=" * 70)
print("""
You have 6% negative, 31% positive, 62% neutral - this is imbalanced!

SOLUTION 1: Class Weighting (What we're using)
   - Give more importance to rare classes (negative)
   - The model penalizes mistakes on negative examples more heavily
   - No data changes needed
   - Setting: class_weight='balanced'

SOLUTION 2: Resampling (Alternative approach)
   - Oversample: Duplicate negative examples (minority class)
   - Undersample: Remove some neutral examples (majority class)
   - SMOTE: Create synthetic negative examples
   - Changes the training data

SOLUTION 3: Different Metrics (What we'll use for evaluation)
   - Don't just look at accuracy (misleading with imbalance!)
   - Use: Precision, Recall, F1-score per class
   - Focus on how well each class is predicted individually

For now, we're using SOLUTION 1 (balanced weights) + SOLUTION 3 (good metrics).
This should give reasonable results without data manipulation.
""")
print("=" * 70)

# ============================================================================
# TRAIN MODEL
# ============================================================================

print("\n[3/5] Training Logistic Regression model...")
print(f"  Max iterations: {MAX_ITER}")
print(f"  Class weights: {CLASS_WEIGHT}")
print(f"  Random state: {RANDOM_STATE}")

# Create and train model
model = LogisticRegression(
    max_iter=MAX_ITER,
    random_state=RANDOM_STATE,
    class_weight=CLASS_WEIGHT,  # This is KEY for handling imbalance!
    solver='lbfgs',  # Good general-purpose solver
    multi_class='multinomial',  # For multi-class classification
    verbose=1  # Show training progress
)

print("\nTraining in progress...")
model.fit(X, y)
print("✓ Training complete!")

# ============================================================================
# EVALUATE ON TRAINING DATA
# ============================================================================

print("\n[4/5] Evaluating model performance...")

# Make predictions
y_pred = model.predict(X)
y_pred_proba = model.predict_proba(X)

# Overall accuracy
accuracy = accuracy_score(y, y_pred)
print(f"\nOverall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Detailed classification report
print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)
print("\nMetrics explanation:")
print("  Precision: Of all predictions for this class, how many were correct?")
print("  Recall:    Of all actual instances of this class, how many did we find?")
print("  F1-score:  Harmonic mean of precision and recall (balanced metric)")
print("  Support:   Number of actual instances of this class")
print()

report = classification_report(y, y_pred, digits=4)
print(report)

# Per-class detailed metrics
print("\n" + "=" * 70)
print("PER-CLASS ANALYSIS")
print("=" * 70)

precision, recall, f1, support = precision_recall_fscore_support(y, y_pred, labels=model.classes_)

for i, class_label in enumerate(model.classes_):
    print(f"\n{class_label.upper()}:")
    print(f"  Precision: {precision[i]:.4f} - {precision[i]*100:.1f}% of predicted {class_label} were correct")
    print(f"  Recall:    {recall[i]:.4f} - Found {recall[i]*100:.1f}% of all actual {class_label} examples")
    print(f"  F1-score:  {f1[i]:.4f} - Overall performance for {class_label}")
    print(f"  Support:   {support[i]} actual examples in training data")

# Confusion Matrix
print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)
cm = confusion_matrix(y, y_pred, labels=model.classes_)
print("\nRows = Actual class, Columns = Predicted class")
print(f"\nClasses order: {list(model.classes_)}")
print("\nConfusion Matrix:")
print(cm)

# Create visual confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=model.classes_, 
            yticklabels=model.classes_,
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix - Logistic Regression\n(Training Data)', fontsize=14, fontweight='bold')
plt.ylabel('Actual Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
print("\n✓ Saved confusion matrix visualization: confusion_matrix.png")

# ============================================================================
# SAVE MODEL
# ============================================================================

print("\n[5/5] Saving trained model...")

with open(MODEL_OUTPUT, 'wb') as f:
    pickle.dump(model, f)

print(f"✓ Model saved to: {MODEL_OUTPUT}")

# Also save metadata
metadata = {
    'classes': list(model.classes_),
    'n_features': X.shape[1],
    'n_samples': len(X),
    'accuracy': accuracy,
    'class_distribution': class_dist,
    'class_weight': CLASS_WEIGHT
}

metadata_file = 'model_metadata.pkl'
with open(metadata_file, 'wb') as f:
    pickle.dump(metadata, f)

print(f"✓ Metadata saved to: {metadata_file}")

# ============================================================================
# SUMMARY AND RECOMMENDATIONS
# ============================================================================

print("\n" + "=" * 70)
print("TRAINING COMPLETE - SUMMARY")
print("=" * 70)

print(f"""
Model: Logistic Regression (Multi-class)
Training samples: {len(X)}
Features: {X.shape[1]}
Classes: {list(model.classes_)}

Overall Accuracy: {accuracy:.4f}

Class Performance:
""")

for i, class_label in enumerate(model.classes_):
    print(f"  {class_label:10s}: Precision={precision[i]:.3f}, Recall={recall[i]:.3f}, F1={f1[i]:.3f}")

print("=" * 70)
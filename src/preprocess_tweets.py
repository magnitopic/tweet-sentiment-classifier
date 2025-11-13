"""
Tweet Preprocessing Script
==========================
This script:
1. Loads the raw tweet CSV
2. Cleans the tweet text
3. Converts text to TF-IDF features
4. Saves as numeric CSV for later model training
"""

import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# ============================================================================
# CONFIGURATION
# ============================================================================

INPUT_FILE = './data/Dataset - Train.csv'
OUTPUT_FILE = 'tweets_processed.csv'

# TF-IDF parameters
MAX_FEATURES = 3000  # Keep top 3000 most common words/phrases
NGRAM_RANGE = (1, 2)  # Use single words and pairs of words

# ============================================================================
# TEXT CLEANING FUNCTIONS
# ============================================================================

def clean_tweet(text):
    """
    Clean a single tweet text.
    
    Steps:
    1. Convert to lowercase
    2. Remove URLs
    3. Remove @mentions
    4. Remove # symbol but keep hashtag text
    5. Remove special characters (keep only letters, numbers, spaces)
    6. Remove extra whitespace
    """
    if pd.isna(text) or text == '':
        return ''
    
    # Convert to string (in case it's not)
    text = str(text)
    
    # Lowercase
    text = text.lower()
    
    # Remove URLs (http, https, www)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    
    # Remove @mentions
    text = re.sub(r'@\w+', '', text)
    
    # Remove # symbol but keep the word (e.g., #SXSW -> SXSW)
    text = re.sub(r'#(\w+)', r'\1', text)
    
    # Remove special characters and digits (keep only letters and spaces)
    # Note: You can keep digits by changing to [^a-z0-9\s]
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def standardize_label(label):
    """
    Convert the label to standardized format.
    
    'Positive emotion' -> 'positive'
    'Negative emotion' -> 'negative'
    'No emotion toward brand or product' -> 'neutral'
    """
    if pd.isna(label) or label == '':
        return 'neutral'
    
    label = str(label).lower()
    
    if 'positive' in label:
        return 'positive'
    elif 'negative' in label:
        return 'negative'
    else:
        return 'neutral'


# ============================================================================
# MAIN PREPROCESSING PIPELINE
# ============================================================================

def preprocess_data(input_file, output_file):
    """
    Main preprocessing function.
    """
    
    print("=" * 60)
    print("TWEET PREPROCESSING PIPELINE")
    print("=" * 60)
    
    # ------------------------------------------------------------------------
    # Step 1: Load Data
    # ------------------------------------------------------------------------
    print("\n[1/5] Loading data...")
    df = pd.read_csv(input_file)
    print(f"✓ Loaded {len(df)} tweets")
    print(f"✓ Columns: {list(df.columns)}")
    
    # ------------------------------------------------------------------------
    # Step 2: Clean Text
    # ------------------------------------------------------------------------
    print("\n[2/5] Cleaning tweet text...")
    df['cleaned_text'] = df['tweet_text'].apply(clean_tweet)
    
    # Remove rows with empty text after cleaning
    original_count = len(df)
    df = df[df['cleaned_text'] != '']
    removed_count = original_count - len(df)
    
    print(f"✓ Cleaned {len(df)} tweets")
    if removed_count > 0:
        print(f"  (Removed {removed_count} empty tweets)")
    
    # Show examples
    print("\nExample cleaned tweets:")
    for i in range(min(3, len(df))):
        print(f"\nOriginal: {df.iloc[i]['tweet_text'][:80]}...")
        print(f"Cleaned:  {df.iloc[i]['cleaned_text'][:80]}...")
    
    # ------------------------------------------------------------------------
    # Step 3: Standardize Labels
    # ------------------------------------------------------------------------
    print("\n[3/5] Standardizing labels...")
    df['label'] = df['is_there_an_emotion_directed_at_a_brand_or_product'].apply(standardize_label)
    
    # Show label distribution
    label_counts = df['label'].value_counts()
    print(f"✓ Label distribution:")
    for label, count in label_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {label:10s}: {count:5d} ({percentage:5.1f}%)")
    
    # ------------------------------------------------------------------------
    # Step 4: Convert Text to TF-IDF Features
    # ------------------------------------------------------------------------
    print(f"\n[4/5] Converting text to TF-IDF features...")
    print(f"  Max features: {MAX_FEATURES}")
    print(f"  N-gram range: {NGRAM_RANGE}")
    
    # Initialize TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        min_df=2,  # Word must appear in at least 2 documents
        max_df=0.95,  # Ignore words that appear in >95% of documents
        strip_accents='unicode',
        lowercase=True
    )
    
    # Fit and transform the text
    tfidf_matrix = vectorizer.fit_transform(df['cleaned_text'])
    
    print(f"✓ Created TF-IDF matrix: {tfidf_matrix.shape}")
    print(f"  ({tfidf_matrix.shape[0]} samples × {tfidf_matrix.shape[1]} features)")
    
    # Get feature names (the actual words/phrases)
    feature_names = vectorizer.get_feature_names_out()
    
    # Show top features by average TF-IDF score
    print("\nTop 20 most important features:")
    avg_tfidf = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
    top_indices = avg_tfidf.argsort()[-20:][::-1]
    for idx in top_indices:
        print(f"  {feature_names[idx]:20s}: {avg_tfidf[idx]:.4f}")
    
    # ------------------------------------------------------------------------
    # Step 5: Save Processed Data
    # ------------------------------------------------------------------------
    print(f"\n[5/5] Saving processed data...")
    
    # Convert sparse matrix to dense dataframe
    tfidf_df = pd.DataFrame(
        tfidf_matrix.toarray(),
        columns=[f'feature_{i}' for i in range(tfidf_matrix.shape[1])]
    )
    
    # Add the label column
    tfidf_df['label'] = df['label'].values
    
    # Optionally, keep original text for reference (helpful for debugging)
    tfidf_df['original_text'] = df['tweet_text'].values
    tfidf_df['cleaned_text'] = df['cleaned_text'].values
    
    # Save to CSV
    tfidf_df.to_csv(output_file, index=False)
    print(f"✓ Saved to: {output_file}")
    print(f"  Shape: {tfidf_df.shape}")
    
    # Also save the vectorizer for later use (when processing test data)
    import pickle
    vectorizer_file = 'tfidf_vectorizer.pkl'
    with open(vectorizer_file, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"✓ Saved vectorizer to: {vectorizer_file}")
    print("  (You'll need this to process the test data the same way)")
    
    # ------------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE!")
    print("=" * 60)
    print(f"\nOutput file: {output_file}")
    print(f"Total samples: {len(tfidf_df)}")
    print(f"Total features: {tfidf_matrix.shape[1]} (TF-IDF) + 1 (label)")
    print(f"\nNext steps:")
    print(f"1. Load '{output_file}' to train your model")
    print(f"2. Use '{vectorizer_file}' to preprocess test data")
    print("=" * 60)


# ============================================================================
# RUN THE PIPELINE
# ============================================================================

if __name__ == '__main__':
    preprocess_data(INPUT_FILE, OUTPUT_FILE)
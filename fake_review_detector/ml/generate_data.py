import pandas as pd
import numpy as np
import os
import random
from datasets import load_dataset
import warnings

warnings.filterwarnings('ignore')

np.random.seed(42)
random.seed(42)

def download_and_prepare_real_data(num_samples=15000):
    print(f"Downloading real Amazon reviews dataset (first {num_samples} samples)...")
    try:
        # We use streaming to make it instant and avoid downloading the huge 600MB file
        dataset = load_dataset("amazon_polarity", split="train", streaming=True)
        # Take only the number of samples we need
        df = pd.DataFrame(list(dataset.take(num_samples)))
        
        # Rename column from 'content' to 'review_text'
        df = df.rename(columns={'content': 'review_text'})
        
        # Simulate Ratings based on polarity label (1 = positive -> 4/5 stars, 0 = negative -> 1/2 stars)
        df['rating'] = df['label'].apply(lambda x: random.choice([4, 5]) if x == 1 else random.choice([1, 2]))
        
        # Simulate IDs since amazon_polarity removes them for privacy
        df['customer_id'] = np.random.randint(1000, 5000, size=len(df))
        df['product_id'] = np.random.randint(100, 500, size=len(df))
        
        # Simulate verified purchase based on realistic distributions (e.g. 75% are verified)
        df['verified_purchase'] = np.random.choice([0, 1], p=[0.25, 0.75], size=len(df))
        
    except Exception as e:
        print(f"Failed to download dataset: {e}")
        return
        
    print("Dataset loaded successfully. Processing features...")
    
    # Ensure all strings
    df['review_text'] = df['review_text'].astype(str)
    
    # Calculate text length
    df['text_length'] = df['review_text'].apply(len)
    
    # 2. Derive Behavioral Features
    # Review Count per User
    review_counts = df.groupby('customer_id').size().reset_index(name='review_count')
    df = pd.merge(df, review_counts, on='customer_id', how='left')
    
    # Rating Deviation per Product
    product_avg_rating = df.groupby('product_id')['rating'].mean().reset_index(name='avg_product_rating')
    df = pd.merge(df, product_avg_rating, on='product_id', how='left')
    df['rating_deviation'] = abs(df['rating'] - df['avg_product_rating']).round(2)
        
    # 3. Heuristics for Fake Label Creation
    # Real datasets often lack explicitly confirmed "Fake" labels, so we simulate an industry approach.
    print("Applying heuristics to generate labels...")
    def is_suspicious(row):
        score = 0
        
        # Rule 1: Very short reviews with extreme ratings
        if row['text_length'] < 30 and (row['rating'] == 5 or row['rating'] == 1):
            score += 2
            
        # Rule 2: Unusually high number of reviews by one user (in this small subset)
        if row['review_count'] >= 4:
            score += 1
            
        # Rule 3: High rating deviation from the product average
        if row['rating_deviation'] > 1.5:
            score += 1
            
        # Rule 4: Unverified purchases
        if row['verified_purchase'] == 0:
            score += 1
            
        # Rule 5: Repetitive text or excessive exclamation points
        if row['review_text'].count('!') > 4 or row['review_text'].isupper():
            score += 1
            
        # Threshold: If score is 2 or higher, we label it as Fake (1)
        return 1 if score >= 2 else 0

    df['label'] = df.apply(is_suspicious, axis=1)
    
    # Print statistics
    fake_count = df['label'].sum()
    genuine_count = len(df) - fake_count
    print(f"Generated Labels - Fake: {fake_count} ({fake_count/len(df)*100:.1f}%), Genuine: {genuine_count}")
    
    # Save processed dataset
    output_cols = ['review_text', 'review_count', 'rating_deviation', 'verified_purchase', 'label']
    df_out = df[output_cols].copy()
    
    os.makedirs('../data', exist_ok=True)
    output_path = '../data/real_reviews.csv'
    df_out.to_csv(output_path, index=False)
    print(f"Successfully processed {len(df_out)} records and saved to {output_path}")

if __name__ == "__main__":
    download_and_prepare_real_data(15000)

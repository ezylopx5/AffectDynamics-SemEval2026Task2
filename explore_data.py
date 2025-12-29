import pandas as pd
import os

# adjust path if needed
data_dir = "data"  # or wherever you put the files

# find csv files
csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
print(f"Found files: {csv_files}\n")

for f in csv_files:
    path = os.path.join(data_dir, f)
    df = pd.read_csv(path)
    
    print(f"=== {f} ===")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nFirst 3 rows:")
    print(df.head(3))
    
    if 'user_id' in df.columns:
        print(f"\nUnique users: {df['user_id'].nunique()}")
    if 'is_words' in df.columns:
        print(f"is_words distribution:\n{df['is_words'].value_counts()}")
    if 'valence' in df.columns:
        print(f"\nValence range: {df['valence'].min()} to {df['valence'].max()}")
        print(f"Arousal range: {df['arousal'].min()} to {df['arousal'].max()}")
    
    print("\n" + "="*50 + "\n")
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

for name, path in [("train","data/processed/train.csv"),("val","data/processed/val.csv"),("test","data/processed/test.csv")]:
    df = pd.read_csv(path)
    print(f"{name}: {len(df)} rows | cols: {list(df.columns)} | labels: {df['label'].value_counts().to_dict()}")

df = pd.read_csv("data/processed/train.csv")
print("Sample text:", repr(df['text'].dropna().iloc[0][:150]))

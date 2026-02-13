import pandas as pd

df = pd.read_csv(r"F:\tahura\Project\DDoS-Detection\data\combined_dataset.csv")

print("Columns in dataset:")
for col in df.columns:
    print(col)
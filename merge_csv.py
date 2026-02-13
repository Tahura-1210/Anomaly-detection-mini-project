import os
import glob
import pandas as pd

csv_dir = r"F:\tahura\Project\DDoS-Detection\csv_output"
output_file = r"F:\tahura\Project\DDoS-Detection\data\combined_dataset.csv"

print("▶ merge_csv.py started...")  # force output


def merge_csv():

    print("\n🔍 Searching for CSV files in:", csv_dir)

    files = glob.glob(os.path.join(csv_dir, "*.csv"))
    print(f"📦 Found {len(files)} CSV file(s).")

    if len(files) == 0:
        print("❌ No CSV files found! Exiting...")
        return

    df_list = []

    for f in files:
        print(f"➡️ Reading: {os.path.basename(f)}")
        try:
            df_list.append(pd.read_csv(f))
        except Exception as e:
            print(f"❌ Error reading {f}: {e}")

    print("\n📊 Merging all CSV files...")
    final = pd.concat(df_list, ignore_index=True)

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    final.to_csv(output_file, index=False)

    print("\n✅ MERGE COMPLETE!")
    print("📁 Saved to:", output_file)
    print("📏 Total rows:", len(final))


if __name__ == "__main__":   # ← ← DO NOT CHANGE THIS
    print("▶ Running main function...")
    merge_csv()
import pandas as pd
from pathlib import Path

def scramble_csv(input_path):
    output_path = input_path.parent / f"{input_path.stem}_scrambled.csv"
    df = pd.read_csv(input_path)
    
    # Shuffle all rows randomly
    df_scrambled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    df_scrambled.to_csv(output_path, index=False)
    print(f"Scrambled {input_path.name} -> {output_path.name}")

if __name__ == "__main__":
    for f in [Path("test4.csv"), Path("test5.csv")]:
        if f.exists():
            scramble_csv(f)
        else:
            print(f"Warning: {f.name} not found.")

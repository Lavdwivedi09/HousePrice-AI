from pathlib import Path
import pandas as pd
def main():
    p=Path(__file__).resolve().parents[1]/"reports/model_comparison.csv"
    if not p.exists(): raise SystemExit("Run python -m ml.train first.")
    print(pd.read_csv(p).to_string(index=False))
if __name__=="__main__": main()

import pandas as pd

df = pd.read_csv("rl-locomotion-comparison.csv", encoding="utf-8-sig")
df.to_csv("rl-locomotion-comparison.csv", index=False, encoding="utf-8-sig")
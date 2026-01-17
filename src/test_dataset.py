from load_data import load_dataset

df = load_dataset("../data/wikipedia.csv")
print("Dataset size:", len(df))
print(df.head())


import pandas as pd

# Load dataset
df = pd.read_csv(
    "data/diabetes_binary_5050split_health_indicators_BRFSS2015.csv"
)

print("Data sebelum preprocessing:", df.shape)

# Menghapus baris duplikat
df = df.drop_duplicates()

print("Data setelah menghapus duplikat:", df.shape)
print("Jumlah duplikat tersisa:", df.duplicated().sum())

# Memisahkan fitur dan target
X = df.drop("Diabetes_binary", axis=1)
y = df["Diabetes_binary"]

print("\nJumlah fitur:", X.shape[1])
print("Jumlah target:", y.shape[0])

print("\nDistribusi target:")
print(y.value_counts())

# Menyimpan dataset bersih
df.to_csv("data/diabetes_clean.csv", index=False)

print("\nDataset bersih berhasil disimpan!")

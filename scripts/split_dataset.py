
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

RANDOM_STATE = 42

metadata = pd.read_csv(
    "data/raw/ham10000/images/HAM10000_metadata.csv"
)

# First split: approximately 2/3 training, 1/3 temporary
split_1 = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_indices, temp_indices = next(
    split_1.split(
        metadata,
        y=metadata["dx"],
        groups=metadata["lesion_id"]
    )
)

train_df = metadata.iloc[train_indices].copy()
temp_df = metadata.iloc[temp_indices].copy()

# Second split: divide temporary data into validation and test
split_2 = StratifiedGroupKFold(
    n_splits=2,
    shuffle=True,
    random_state=RANDOM_STATE
)

val_indices, test_indices = next(
    split_2.split(
        temp_df,
        y=temp_df["dx"],
        groups=temp_df["lesion_id"]
    )
)

val_df = temp_df.iloc[val_indices].copy()
test_df = temp_df.iloc[test_indices].copy()

# Save datasets
train_df.to_csv("data/splits/train.csv", index=False)
val_df.to_csv("data/splits/val.csv", index=False)
test_df.to_csv("data/splits/test.csv", index=False)

# Display results
for name, df in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:
    print(f"\n{name}:")
    print("Images:", len(df))
    print("Unique lesions:", df["lesion_id"].nunique())
    print("\nClass distribution:")
    print(df["dx"].value_counts().sort_index())

# Verify no lesion leakage
train_groups = set(train_df["lesion_id"])
val_groups = set(val_df["lesion_id"])
test_groups = set(test_df["lesion_id"])

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

assert len(train_df) + len(val_df) + len(test_df) == len(metadata)

print("\nSUCCESS: No lesion leakage.")
print("SUCCESS: All images accounted for.")

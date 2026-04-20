import pandas as pd
import ast
from sklearn.model_selection import train_test_split

train_df = pd.read_csv('./data/new_train_data.csv')
val_df = pd.read_csv('./data/new_dev_data.csv')

all_data = pd.concat([train_df, val_df], ignore_index=True)
all_data['impact'] = all_data['labels'].map(lambda x: 'Impacts' in x)

new_train, new_val = train_test_split(all_data, test_size=0.15, random_state=42, shuffle=True, stratify=all_data['impact'])

new_train.to_csv('./data/train_re-split.csv', index=False)
new_val.to_csv('./data/dev_re-split.csv', index=False)

import array
import json
import time

import numpy as np
import pandas as pd

PATH = 'data/raw/amazon/Cell_Phones_and_Accessories.jsonl'
OUT = 'data/processed/cell_phones_5core.parquet'

t0 = time.time()
users, items = {}, {}
U, I, T = array.array('i'), array.array('i'), array.array('q')
with open(PATH, encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        U.append(users.setdefault(r['user_id'], len(users)))
        I.append(items.setdefault(r['parent_asin'], len(items)))
        T.append(r['timestamp'])
print('raw:', len(U), 'users:', len(users), 'items:', len(items), 'minutes:', round((time.time() - t0) / 60, 1))

df = pd.DataFrame({
    'user_id': np.array(U, dtype=np.int32),
    'item_id': np.array(I, dtype=np.int32),
    'timestamp': np.array(T, dtype=np.int64),
})
df = df.sort_values('timestamp').drop_duplicates(['user_id', 'item_id'], keep='first')
print('after dedupe:', len(df))

while True:
    n = len(df)
    df = df[df.groupby('user_id')['item_id'].transform('size') >= 5]
    df = df[df.groupby('item_id')['user_id'].transform('size') >= 5]
    if len(df) == n:
        break
print('5-core:', len(df), df['user_id'].nunique(), df['item_id'].nunique())
df.to_parquet(OUT)
pd.Series(list(users.keys()), name='user_id').to_frame().to_parquet('data/processed/cell_phones_users.parquet')
pd.Series(list(items.keys()), name='parent_asin').to_frame().to_parquet('data/processed/cell_phones_items.parquet')
import json

import numpy as np
import pandas as pd

META = 'data/raw/amazon/meta_Cell_Phones_and_Accessories.jsonl'

df = pd.read_parquet('data/processed/cell_phones_5core.parquet', columns=['item_id'])
item_ids = np.sort(df['item_id'].unique())
saved = np.load('data/processed/cell_phones_item_ids.npy')
assert (saved == item_ids).all(), 'item order differs from the saved item_ids'

names = pd.read_parquet('data/processed/cell_phones_items.parquet')['parent_asin'].to_numpy()
wanted = {names[i]: int(i) for i in item_ids}

info = {}
with open(META, encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        pid = r.get('parent_asin')
        if pid in wanted:
            cats = r.get('categories') or []
            info[wanted[pid]] = (r.get('title') or '', cats[1] if len(cats) > 1 else 'Unknown')
print('items with metadata:', len(info), 'of', len(item_ids))

out = pd.DataFrame({
    'item_pos': np.arange(len(item_ids)),
    'parent_asin': [names[i] for i in item_ids],
    'title': [info.get(int(i), ('', 'Unknown'))[0] for i in item_ids],
    'subcat': [info.get(int(i), ('', 'Unknown'))[1] for i in item_ids],
})
out.to_parquet('data/processed/cell_phones_titles.parquet')
print('empty titles:', int((out['title'] == '').sum()))
print(out.sample(5, random_state=0).to_string())

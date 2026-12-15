import json
from collections import Counter

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

META = 'data/raw/amazon/meta_Cell_Phones_and_Accessories.jsonl'
K = 50  # most common sub-categories kept; everything else goes to "other"

df = pd.read_parquet('data/processed/cell_phones_5core.parquet', columns=['item_id'])
item_ids = np.sort(df['item_id'].unique())
names = pd.read_parquet('data/processed/cell_phones_items.parquet')['parent_asin'].to_numpy()
wanted = {names[i]: int(i) for i in item_ids}

info = {}
with open(META, encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        pid = r.get('parent_asin')
        if pid in wanted:
            info[wanted[pid]] = (r.get('title') or '', r.get('categories') or [])
print('items with metadata:', len(info), 'of', len(item_ids))

titles = [info.get(i, ('', []))[0] for i in item_ids]
subs = [c[1] if len(c) > 1 else 'Unknown' for c in (info.get(i, ('', []))[1] for i in item_ids)]

top = [c for c, _ in Counter(subs).most_common(K)]
pos = {c: j for j, c in enumerate(top)}
flags = np.zeros((len(item_ids), K + 1), dtype=np.float32)
for row, s in enumerate(subs):
    flags[row, pos.get(s, K)] = 1.0

model = SentenceTransformer('all-MiniLM-L6-v2')
emb = model.encode(titles, batch_size=128, normalize_embeddings=True,  show_progress_bar=True).astype(np.float32)

np.save('data/processed/cell_phones_item_ids.npy', item_ids)
np.save('data/processed/cell_phones_title_emb.npy', emb)
np.save('data/processed/cell_phones_subcat.npy', flags)
print('title emb:', emb.shape, 'subcat flags:', flags.shape)
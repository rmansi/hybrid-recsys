import json
import sys
import time

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

META = 'data/raw/amazon/meta_Cell_Phones_and_Accessories.jsonl'
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None   # e.g. 2000 for a timing test
P = 'data/processed/'

item_ids = np.load(P + 'cell_phones_item_ids.npy')
names = pd.read_parquet(P + 'cell_phones_items.parquet')['parent_asin'].to_numpy()
wanted = {names[i]: int(i) for i in item_ids}

texts = {}
with open(META, encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        pid = r.get('parent_asin')
        if pid in wanted:
            parts = [r.get('title') or '', r.get('store') or '',
                     ' '.join(r.get('features') or []), ' '.join(r.get('description') or [])]
            texts[wanted[pid]] = ' | '.join(p for p in parts if p)[:1500]

ordered = [texts.get(int(i), '') for i in item_ids]
print('items with text:', sum(1 for t in ordered if t), 'of', len(ordered))
print('median chars:', int(np.median([len(t) for t in ordered])))

if LIMIT:
    ordered = ordered[:LIMIT]
model = SentenceTransformer('all-MiniLM-L6-v2')
model.max_seq_length = 256
t0 = time.time()
emb = model.encode(ordered, batch_size=128, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
mins = (time.time() - t0) / 60
print('encoded', len(ordered), 'in', round(mins, 1), 'minutes')
if LIMIT:
    print('estimated full run:', round(mins * len(item_ids) / LIMIT, 1), 'minutes')
else:
    np.save(P + 'cell_phones_text_emb.npy', emb)
    print('saved', emb.shape)
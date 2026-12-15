import html
import json
import random
import re
from pathlib import Path

import streamlit as st

# ---- customize here ----
APP_TITLE = 'Hybrid recommender'
APP_SUBTITLE = 'Amazon Cell Phones & Accessories · validation Recall@10 ≈ 0.04'
ACCENT = '#1D9E75'   # hybrid pick that ALS did not make
NEW = '#7F77DD'      # new-product slot
HIT = '#EF9F27'      # actual next purchase
MUTED = '#878787'    # ALS pick the hybrid left out
# ------------------------

st.set_page_config(page_title=APP_TITLE, layout='wide', initial_sidebar_state='collapsed')

st.markdown("""
<style>
.status { font-size: .85rem; margin: 2px 0 0 0; }
header[data-testid="stHeader"] { display: none; }
.block-container { padding-top: 1.5rem; max-width: 1700px; }
.hero { font-size: 1.8rem; font-weight: 700; margin: 0; line-height: 1.2; margin-bottom: 8px }
.hero-sub { font-size: .85rem; opacity: .6; margin: 2px 0 0 0; }
.sec { font-size: 1.05rem; font-weight: 600; margin: 0 0 2px 0; }
.sec.gap { margin-top: 10px; }
.sub { font-size: .8rem; opacity: .6; margin: 0 0 10px 0; }
.card { display: flex; align-items: center; gap: 12px; box-sizing: border-box; height: 76px;
        padding: 0 14px; margin: 0 0 8px 0; border: 1px solid rgba(128,128,128,.22);
        border-radius: 10px; background: rgba(128,128,128,.06); }
.card.strip { height: 78px; flex-direction: column; align-items: flex-start; justify-content: flex-start;
              gap: 0; padding: 0 12px; }
.card.row { height: 38px; margin: 0 0 4px 0; }
.rank { flex: none; width: 1.4rem; text-align: center; opacity: .45; font-size: .9rem; }
.body { min-width: 0; flex: 1; align-self: stretch; padding-top: 10px; }
.strip .body { flex: none; width: 100%; }
.c { display: flex; align-items: center; height: 16px; margin: 0 0 3px 0; font-size: .74rem; }
.cat { opacity: .55; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.chip { flex: none; font-size: .7rem; line-height: 1.5; padding: 0 8px; border-radius: 999px;
        margin-left: 8px; border: 1px solid; }
.t { font-size: .9rem; line-height: 1.3; max-height: 2.6em; overflow: hidden; }
.strip .t { font-size: .8rem; }
.t1 { flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; font-size: .88rem; }
.cat1 { flex: none; margin-left: 8px; font-size: .72rem; opacity: .55; white-space: nowrap; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load():
    return json.loads((Path(__file__).parent / 'demo_data.json').read_text(encoding='utf-8'))


DANGLING = {"and", "with", "for", "of", "the", "a", "an", "to", "in", "on", "by", "or", "&", "+", "-", "/"}

def clean_title(t, n=70):
    t = re.sub(r"\([^)]*\)|\[[^\]]*\]|【[^】]*】", "", t)   # drop (..), [..], 【..】
    t = re.sub(r"\s+", " ", t).strip()
    for sep in (" - ", " | ", ", "):                       # cut at the first natural break
        i = t.find(sep)
        if i >= 25:
            t = t[:i]
            break
    if len(t) > n:                                         # still long: cut at a word boundary
        words = t[:n].rsplit(" ", 1)[0].split()
        while words and words[-1].lower().strip(",.-|&+/") in DANGLING:
            words.pop()                                    # don't end on "with", "for", "&" ...
        t = " ".join(words)
    return t.rstrip(" ,.-|&+:;/")


def section(title, sub=None, gap=False):
    s = f'<div class="sec{" gap" if gap else ""}">{html.escape(title)}</div>'
    if sub:
        s += f'<div class="sub">{html.escape(sub)}</div>'
    st.markdown(s, unsafe_allow_html=True)


def card(item, rank=None, tag=None, color=None, strip=False, highlight=False):
    r = f'<div class="rank">{rank}</div>' if rank is not None else ''
    chip = ''
    if tag:
        chip = (f'<span class="chip" style="color:{color};border-color:{color}66;'
                f'background:{color}1a;">{html.escape(tag)}</span>')
    style = f'border-color:{HIT};background:{HIT}1f;' if highlight else ''
    name = clean_title(item['title'], 52 if strip else 76)
    cat = '' if item['category'] == 'Unknown' else item['category']
    if strip:
        st.markdown(
            f'<div class="card strip" style="{style}">{r}<div class="body">'
            f'<div class="c"><span class="cat">{html.escape(cat)}</span>{chip}</div>'
            f'<div class="t" title="{html.escape(item["title"])}">{html.escape(name)}</div></div></div>',
            unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div class="card row" style="{style}">{r}'
            f'<div class="t1" title="{html.escape(item["title"])}">{html.escape(name)}</div>'
            f'{chip}<span class="cat1">{html.escape(cat)}</span></div>',
            unsafe_allow_html=True)


data = load()
users = data['users']
names = [u['name'] for u in users]
n = data['n_users']

# ---- header with user controls ----
try:
    c1, c2, c3 = st.columns([5, 2, 1.3], vertical_alignment='center')
except TypeError:
    c1, c2, c3 = st.columns([5, 2, 1.3])
with c1:
    st.markdown(f'<div class="hero">{html.escape(APP_TITLE)}</div>'
                f'<div class="hero-sub">{html.escape(APP_SUBTITLE)}</div>', unsafe_allow_html=True)
with c2:
    pick = st.selectbox('User', names, key='pick', label_visibility='collapsed')
with c3:
    st.button('Random user', use_container_width=True,
              on_click=lambda: st.session_state.update(pick=random.choice(names)))
u = users[names.index(pick)]


# ---- history strip + bought next ----
la, lb = st.columns([5, 1])
with la:
    section(u['name'], f'{u["history_size"]} past purchases, latest 5 shown (oldest first)')
with lb:
    section('Bought next', 'Held out')
cols = st.columns(6)
hist = u['history'][-5:]
for i in range(5):
    if i < len(hist):
        with cols[i]:
            card(hist[i], strip=True)
with cols[5]:
    card(u['next_item'], strip=True, highlight=True)

def hit_rank(lst):
    for i, r in enumerate(lst, 1):
        if r['hit']:
            return i
    return None

rk_h, rk_a = hit_rank(u['hybrid']), hit_rank(u['als'])
if rk_h or rk_a:
    parts = [f'Hybrid rank {rk_h}' if rk_h else 'not in Hybrid top 10',
             f'ALS rank {rk_a}' if rk_a else 'not in ALS top 10']
    msg, col = 'Held-out purchase found: ' + ' · '.join(parts), HIT
else:
    msg, col = 'Held-out purchase: not in either top 10 (this happens for most users)', MUTED
st.markdown(f'<div class="status" style="color:{col};">{html.escape(msg)}</div>', unsafe_allow_html=True)

# ---- two lists ----
als_asins = {r['asin'] for r in u['als']}
hyb_asins = {r['asin'] for r in u['hybrid']}
left, right = st.columns(2, gap='large')

with left:
    section('Hybrid top 10', gap=True)
    for i, r in enumerate(u['hybrid'], 1):
        tag, color = None, None
        if r['hit']:
            tag, color = 'bought next', HIT
        elif r['cold']:
            tag, color = 'new product', NEW
        elif r['asin'] not in als_asins:
            tag, color = 'blend pick', ACCENT
        card(r, rank=i, tag=tag, color=color, highlight=r['hit'])

with right:
    section('ALS top 10', gap=True)
    for i, r in enumerate(u['als'], 1):
        tag, color = None, None
        if r['hit']:
            tag, color = 'bought next', HIT
        elif r['asin'] not in hyb_asins:
            tag, color = 'not in hybrid', MUTED
        card(r, rank=i, tag=tag, color=color, highlight=r['hit'])

with st.expander('About this demo'):
    st.markdown(
        f'Each user has one held-out purchase that the models never saw, so most lists miss it. Across these {n} '
        f'random users it appeared in the ALS list {data["als_hits"]} times and in the hybrid list '
        f'{data["hybrid_hits"]} times, in line with a validation Recall@10 of about 0.04. A miss does not mean the '
        'list is bad.\n\n'
        'The hybrid fills nine slots from a blend of ALS and a content-based two-tower model, and reserves the last '
        'slot for a product the system never saw in training, which ALS cannot recommend. That slot costs about 6% '
        'warm recall on test. Badges: "blend pick" means ALS alone did not have it in its top 10; "not in hybrid" '
        'marks an ALS pick the hybrid dropped; "new product" is the reserved slot. Full results and limitations: '
        '[github.com/rmansi/hybrid-recsys](https://github.com/rmansi/hybrid-recsys).'
    )
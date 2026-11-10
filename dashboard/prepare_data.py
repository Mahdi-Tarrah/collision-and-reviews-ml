"""Aggregate everything the dashboard shows into dashboard/data.json (run after the notebooks)."""
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "review_analytics" / "src"))
from common import OUT as REV_OUT, load_train  # noqa: E402

OUT = ROOT / "dashboard" / "data.json"
out = {}
df = load_train()
print("df", df.shape, flush=True)

# Rating distribution
c = df['overall'].value_counts().sort_index()
out['ratings'] = {'count': c.tolist(), 'share': (c / c.sum() * 100).round(2).tolist(),
             'bbse': [21.0, 18.0, 22.3, 18.7, 20.1]}
out['kpi'] = {'raw': 838944, 'dups': 838944 - len(df), 'clean': len(df), 'mean': round(df['overall'].mean(), 3),
              'products': int(df['asin'].nunique()), 'users': int(df['reviewerID'].nunique()),
              'brands': int(df['brand'].nunique())}

# Most helpful reviewers
tv = df.groupby('reviewerID').agg(name=('reviewerName', 'first'), votes=('vote', 'sum'), n=('overall', 'size'),
                                  mean=('overall', 'mean')).sort_values('votes', ascending=False).head(25)
out['reviewers'] = [{'name': str(r.name_), 'votes': int(r.votes), 'n': int(r.n), 'mean': round(r.mean_, 2)}
             for r in tv.rename(columns={'name': 'name_', 'mean': 'mean_'}).itertuples()]
nm = df['reviewerName'].value_counts().head(3)
out['reviewers_names'] = [{'name': k, 'reviews': int(v), 'ids': int(df.loc[df['reviewerName'] == k, 'reviewerID'].nunique())}
                   for k, v in nm.items()]

# Review lengths
ln = df['reviewText'].str.len()
edges = list(range(200, 5001, 100)) + [int(ln.max()) + 1]
length_hist = {'edges': edges[:-1], 'all': np.histogram(ln, bins=edges)[0].tolist(), 'by': {}, 'pct': {}}
for r in range(1, 6):
    l = ln[df['overall'] == r]
    length_hist['by'][r] = np.histogram(l, bins=edges)[0].tolist()
    length_hist['pct'][r] = [int(l.median()), int(l.quantile(.95))]
length_hist['pct']['all'] = [int(ln.median()), int(ln.quantile(.9)), int(ln.quantile(.95)), int(ln.quantile(.99)), int(ln.max())]
out['lengths'] = length_hist

# Products with the most five-star reviews
five = df[df['overall'] == 5]
tp = five.groupby('asin').agg(brand=('brand', 'first'), title=('title', 'first'), five=('overall', 'size')) \
    .sort_values('five', ascending=False).head(25)
allc = df.groupby('asin')['overall'].agg(['size', 'mean'])
tp = tp.join(allc)
out['products'] = [{'asin': a, 'brand': str(r.brand), 'title': str(r.title), 'five': int(r.five), 'all': int(r['size']),
              'mean': round(r['mean'], 2)} for a, r in tp.iterrows()]

# Brand ratings
br = df.groupby('brand')['overall'].agg(n='size', mean='mean', five=lambda s: (s == 5).mean(),
                                        neg=lambda s: (s <= 2).mean()).sort_values('n', ascending=False).head(30)
out['brands'] = [{'brand': b, 'n': int(r.n), 'mean': round(r['mean'], 3), 'five': round(r.five * 100, 1),
              'neg': round(r.neg * 100, 1)} for b, r in br.iterrows()]

# extras
v = df.groupby('overall')['vote'].agg(mean='mean', share=lambda s: (s > 0).mean())
ver = pd.crosstab(df['verified'], df['overall'], normalize='index') * 100
m = df.groupby(df['date'].dt.to_period('M'))['overall'].agg(n='size', mean='mean', neg=lambda s: (s <= 2).mean())
m = m[m['n'] >= 1000]
s = df['summary'].str.lower().str.strip()
ts = df.groupby(s)['overall'].agg(n='size', mean='mean').sort_values('n', ascending=False).head(15)
out['extras'] = {'vote_mean': v['mean'].round(3).tolist(), 'vote_share': (v['share'] * 100).round(1).tolist(),
             'ver': {'verified': ver.loc[True].round(1).tolist(), 'not': ver.loc[False].round(1).tolist(),
                     'n_ver': int(df['verified'].sum()), 'n_not': int((~df['verified']).sum())},
             'month': {'m': [str(p) for p in m.index], 'n': m['n'].tolist(), 'mean': m['mean'].round(3).tolist(),
                       'neg': (m['neg'] * 100).round(1).tolist()},
             'summary': [{'s': k, 'n': int(r.n), 'mean': round(r['mean'], 2)} for k, r in ts.iterrows()]}
print('basic done', flush=True)

# Distinctive words
TAG = re.compile(r'<[^>]+>|https?://\S+|www\.\S+')
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
def tokens(t):
    t = TAG.sub(' ', html.unescape(t)).lower().replace('\u2019', "'")
    return WORD.findall(t)
df['sentiment'] = df['overall'].map({1: 'negative', 2: 'negative', 3: 'neutral', 4: 'positive', 5: 'positive'})
counts = {}
for name, g in df.groupby('sentiment'):
    cc = Counter()
    for t in g['reviewText']:
        cc.update(tokens(t))
    counts[name] = cc
    print('tokens', name, flush=True)
clean = {n: {w: k for w, k in cc.items() if w not in ENGLISH_STOP_WORDS and len(w) > 2 and "'" not in w}
         for n, cc in counts.items()}
total = {n: sum(cc.values()) for n, cc in counts.items()}
def distinct(name, min_count=1000):
    others = [n for n in clean if n != name]
    ot = sum(total[n] for n in others)
    return {w: (k / total[name]) / ((sum(clean[o].get(w, 0) for o in others) + 1) / ot)
            for w, k in clean[name].items() if k >= min_count}
word_stats = {}
for n in ['positive', 'neutral', 'negative']:
    d = Counter(distinct(n)).most_common(25)
    f = Counter(clean[n]).most_common(25)
    word_stats[n] = {'distinct': [[w, round(x, 2)] for w, x in d], 'frequent': [[w, int(k)] for w, k in f],
             'reviews': int((df['sentiment'] == n).sum())}
word_stats['warranty_score'] = round(distinct('negative')['warranty'], 1)
pt = {w for w, _ in Counter(clean['positive']).most_common(50)}
nt = {w for w, _ in Counter(clean['negative']).most_common(50)}
word_stats['shared50'] = len(pt & nt)
out['words'] = word_stats

# Warranty analysis
tb = pd.read_csv(REV_OUT / 'warranty' / 'warranty_by_product.csv')
t3 = tb[tb['n_warranty'] >= 3]
out['warranty'] = {'products': [[r.asin, str(r.brand), str(r.title)[:110], int(r.n_warranty), float(r.mean_warranty),
                           int(r.n_all), float(r.mean_all), float(r.diff)] for r in t3.itertuples()],
             'n_products': len(tb), 'n3': int((tb['n_warranty'] >= 3).sum()), 'n5': int((tb['n_warranty'] >= 5).sum()),
             'n10': int((tb['n_warranty'] >= 10).sum())}
bw = tb.assign(sw=tb['n_warranty'] * tb['mean_warranty']).groupby('brand').agg(nw=('n_warranty', 'sum'), sw=('sw', 'sum'))
bw['mean_w'] = bw['sw'] / bw['nw']
bm = df.groupby('brand')['overall'].agg(n='size', mean='mean')
bw = bw.join(bm)
bw = bw[bw['nw'] >= 40].sort_values('nw', ascending=False)
out['warranty']['brands'] = [[b, int(r.nw), round(r.mean_w, 2), int(r.n), round(r['mean'], 2)] for b, r in bw.iterrows()]

# Rating model
cfg = json.load(open(REV_OUT / "rating_model" / "final_config.json", encoding="utf-8"))
# full-precision scores from results.csv (the config keeps 4 decimals, and 0.7305 would display as 73.0%)
res = pd.read_csv(REV_OUT / "rating_model" / "results.csv")
cfg["results"] = [{k: (None if isinstance(v, float) and v != v else round(v, 6) if isinstance(v, float) else v)
                   for k, v in r.items()} for r in res.to_dict("records")]
out["model"] = cfg

# Dashcam model (only if the video model has been trained and scored)
dash = ROOT / "collision_anticipation" / "results"
if (dash / "test_scores.json").exists():
    out["dashcam"] = {"test": json.load(open(dash / "test_scores.json")), "history": json.load(open(dash / "history_val.json"))}
    if (dash / "reference_scores.json").exists():
        out["dashcam"]["reference"] = json.load(open(dash / "reference_scores.json"))
else:
    out["dashcam"] = None

json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
print("saved", OUT, OUT.stat().st_size)

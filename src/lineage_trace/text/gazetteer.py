"""Gazetteer for correcting OCR words (research: text4lex.py, bodies unchanged).

Lexicon = US place names with coordinates (kelvins/US-Cities-Database, 29.9k places, data/us_cities.csv), the county
names (placed at the mean of their places), state names, and a short list of map words (PIPE, LINE, RIVER...).
A recognised word is replaced by a lexicon word when that word belongs to a place / county / state close to where the
word sits on the map and the spelling is close enough."""
import csv
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

LEX_CSV = str(Path(__file__).resolve().parent / 'data' / 'us_cities.csv')


MAP_WORDS = ['pipe', 'line', 'river', 'creek', 'fork', 'field', 'fields', 'gas', 'oil', 'lake', 'city', 'mt', 'mount',
             'big', 'little', 'north', 'south', 'east', 'west', 'new', 'port', 'fort', 'saint', 'st', 'company',
             'natural', 'pool', 'pools', 'county', 'station', 'compressor', 'refinery', 'gulf', 'mexico', 'canada', 'ocean']


@lru_cache(maxsize=2_000_000)
def lev(a, b):
    """edit distance"""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@lru_cache(maxsize=2_000_000)
def lev_infix(frag, word):
    """edit distance of frag against the best-matching substring of word (fragment of a longer word)"""
    n, m = len(frag), len(word)
    prev = [0] * (m + 1)               # free start anywhere in word
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (frag[i - 1] != word[j - 1]))
        prev = cur
    return min(prev)                   # free end


@lru_cache(None)
def entries():
    """list of (token, kind, lat, lon); kind in place / county / state / word (no location)"""
    rows = list(csv.DictReader(open(LEX_CSV)))
    out = []
    county = {}
    state = {}
    for r in rows:
        lat, lon = float(r['LATITUDE']), float(r['LONGITUDE'])
        name = r['CITY'].lower()
        toks = [t for t in re.split(r'[^a-z]+', name) if t]
        for t in toks:
            out.append((t, 'place', lat, lon))
        if len(toks) > 1:
            out.append((''.join(toks), 'place', lat, lon))      # 'bowlinggreen' read as one word
        if toks and toks[0] == 'mount':
            out.append(('mt', 'place', lat, lon))
        county.setdefault((r['STATE_CODE'], r['COUNTY'].lower()), []).append((lat, lon))
        state.setdefault(r['STATE_NAME'].lower(), []).append((lat, lon))
    for (sc, cn), pts in county.items():
        lat, lon = np.mean(pts, 0)
        for t in re.split(r'[^a-z]+', cn):
            if t:
                out.append((t, 'county', float(lat), float(lon)))
    for sn, pts in state.items():
        lat, lon = np.mean(pts, 0)
        for t in re.split(r'[^a-z]+', sn):
            if t:
                out.append((t, 'state', float(lat), float(lon)))
    for w in MAP_WORDS:
        out.append((w, 'word', None, None))
    return out


@lru_cache(None)
def _arrays():
    E = entries()
    lat = np.array([e[2] if e[2] is not None else np.nan for e in E])
    lon = np.array([e[3] if e[3] is not None else np.nan for e in E])
    return E, lat, lon


RADIUS_KM = dict(place=35, county=90, state=700)


@lru_cache(None)
def _kind_arrays():
    E, la, lo = _arrays()
    kinds = np.array([e[1] for e in E])
    words = np.array([e[0] for e in E], dtype=object)
    return kinds, words


def nearby(lat, lon, radius=None):
    """{word: (kind, km)} for lexicon words within the kind's radius of (lat, lon), plus the map words"""
    radius = radius or RADIUS_KM
    E, la, lo = _arrays()
    kinds, words = _kind_arrays()
    d = 111.2 * np.hypot(la - lat, (lo - lon) * math.cos(math.radians(lat)))
    lim = np.zeros(len(E))
    for k, r in radius.items():
        lim[kinds == k] = r
    idx = np.where(d <= lim)[0]                 # NaN (map words) compare False
    keep = {}
    for i in idx[np.argsort(d[idx])]:
        t = words[i]
        if t not in keep:
            keep[t] = (kinds[i], float(d[i]))
    for w in MAP_WORDS:
        keep.setdefault(w, ('word', 0.0))
    return keep


class MapRef:
    """stands in for a crop id on whole maps: lonlat(x, y) -> (lat, lon) in the image being processed"""
    def __init__(self, lonlat, kmpp, name='map'):
        self.lonlat, self.kmpp, self.name = lonlat, kmpp, name

    def __getitem__(self, k):           # cid[:4] is used for the sheet year
        return self.name[k]


@lru_cache(None)
def all_words():
    return frozenset(e[0] for e in entries())


def pix2lonlat(ref, x, y, pad=None):
    """(lat, lon) of pixel (x, y) of the image being processed; ref is a MapRef"""
    return ref.lonlat(x, y)


def km_per_px(ref):
    return ref.kmpp

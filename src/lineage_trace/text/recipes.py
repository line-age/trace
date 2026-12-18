"""Which OCR passes run on which kind of sheet (research: fastmap.py, bodies unchanged).

fast mode (about 1-1.5 min per map): PROFILES, picked from the sheet measurements by `pick_profile`.
quality mode (about 8-10 min per map on 4 CPU cores, recommended): `quality_specs`."""
import re


PROFILES = {
    'screens_wide': [('dl', 0, 'all', 1536), ('bk', 0, 'all', 1536), ('bk', 45, 'num', 1024), ('bk', 315, 'num', 1024)],
    'screens_thin': [('dl', 0, 'all', 1536), ('bk', 0, 'all', 2048), ('bk', 45, 'num', 1536), ('bk', 315, 'num', 1536)],
    'plain_colour': [('dl', 0, 'all', 2048), ('dl', 270, 'all', 2048), ('green', 0, 'all', 2048), ('red', 0, 'all', 2048),
                     ('green', 45, 'num', 1536), ('green', 315, 'num', 1536)],
    'plain':        [('dl', 0, 'all', 2048), ('dl', 45, 'num', 1536), ('dl', 315, 'num', 1536)],
}


def quality_specs(kind, side, M='v6m'):
    """quality mode (~10 min per map): PP-OCRv6 medium on the main upright pass (lines removed), PP-OCRv6 small on
    the other passes: 270 deg, black ink (screen sheets) or green / red layers (Kentucky sheets), the page squeezed to
    half width (letter-spaced names), turned 30 / 60 / 300 / 330 deg for numbers (and green 45 / 315 deg)"""
    SW = (30, 60, 300, 330)
    if kind == 'screens':
        return ([('dl', 0, 'all', side, M, M), ('dl', 270, 'all', side, 'v6', 'v6'), ('bk', 0, 'all', side, 'v6', 'v6'),
                 ('sq', 0, 'all', side, 'v6', 'v6')] + [(s, a, 'num', side, 'v6', 'v6') for s in ('dl', 'bk') for a in SW])
    return ([('dl', 0, 'all', side, M, M), ('dl', 270, 'all', side, 'v6', 'v6'), ('green', 0, 'all', side, 'v6', 'v6'),
             ('red', 0, 'all', side, 'v6', 'v6'), ('sq', 0, 'all', side, 'v6', 'v6')]
            + [('dl', a, 'num', side, 'v6', 'v6') for a in SW] + [('green', a, 'num', side, 'v6', 'v6') for a in (45, 315)])


def pick_profile(props):
    if props['screens']:
        return 'screens_wide' if props['line_width'] >= 4.5 else 'screens_thin'
    return 'plain_colour' if props['colour_share'] > 0.025 else 'plain'


def kind_of(d):
    t = re.sub(r'[^0-9a-z]', '', d['t'].lower())
    if t.isdigit():
        return 'number'
    lx = d.get('lex')
    if isinstance(lx, dict):
        return 'word' if lx.get('kind') == 'word' else ('known' if lx.get('kind') == 'known' else lx.get('kind'))
    return 'other'

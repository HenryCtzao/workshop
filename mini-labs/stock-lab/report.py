"""Offline daily inventory simulation. Run with Python 3.10+."""
from datetime import date, timedelta
import json
import math
from pathlib import Path
from random import Random
import sqlite3

ROOT = Path(__file__).resolve().parent


def generate(db):
    rng = Random(42)
    db.execute("""CREATE TABLE daily(
      day TEXT, dealer TEXT, model TEXT, promo INTEGER, opening INTEGER,
      sold INTEGER, lost INTEGER, PRIMARY KEY(day,dealer,model),
      CHECK(sold BETWEEN 0 AND opening AND lost>=0))""")
    for dealer in ['广州店', '深圳店']:
        for model, demand in [('A', 7), ('B', 4), ('C', 1)]:
            stock = demand * 6
            for i in range(42):
                day = date(2026, 1, 1) + timedelta(days=i)
                promo = int(i in (12, 13, 14, 28, 29))
                if i and i % 5 == 0:
                    stock += demand*5 + (3 if dealer == '广州店' else 0)
                wanted = max(0, demand*(1+promo) + rng.randint(-2, 2))
                if model == 'C' and i < 8:
                    wanted = 0
                sold = min(stock, wanted)
                db.execute("INSERT INTO daily VALUES(?,?,?,?,?,?,?)",
                           (day.isoformat(), dealer, model, promo, stock, sold, wanted-sold))
                stock -= sold
    gaps = db.execute("""SELECT COUNT(*) FROM (
        SELECT julianday(day)-julianday(lag(day) OVER(
        PARTITION BY dealer,model ORDER BY day)) AS delta FROM daily) WHERE delta<>1""").fetchone()[0]
    if gaps:
        raise ValueError('Missing calendar days')


def query(db):
    sql = (ROOT / 'inventory.sql').read_text(encoding='utf8')
    return [dict(r) for r in db.execute(sql)]


def wape(rows, field):
    total = sum(r['sold'] for r in rows)
    return sum(abs(r['sold']-r[field]) for r in rows)/total if total else None


def test(db, rows):
    assert len(rows) == 210
    assert sum(r['cover_days'] is None for r in rows) >= 2
    for row in rows:
        hist = db.execute("""SELECT sold FROM daily WHERE dealer=? AND model=? AND day<?
              ORDER BY day DESC LIMIT 7""", (row['dealer'], row['model'], row['day'])).fetchall()
        assert row['prior'] == hist[0][0]
        assert row['forecast'] == sum(h[0] for h in hist)/7
        assert row['order_qty'] == max(0, math.ceil(3*row['forecast'])-row['opening'])
    db.execute("SAVEPOINT check_future")
    db.execute("UPDATE daily SET sold=0 WHERE day>='2026-02-01'")
    changed = query(db)
    assert all(r['forecast']==s['forecast'] for r,s in zip(rows, changed) if r['day']<='2026-02-01')
    db.execute("ROLLBACK TO check_future")
    assert wape([dict(sold=0, prior=1)], 'prior') is None


if __name__ == '__main__':
    db = sqlite3.connect(':memory:')
    db.row_factory = sqlite3.Row
    db.create_function('ceil', 1, math.ceil)
    generate(db)
    rows = query(db)
    test(db, rows)
    for promo in [None, 0, 1]:
        sample = [r for r in rows if promo is None or r['promo']==promo]
        print('promo', promo, len(sample), 'yesterday %.3f MA7 %.3f' %
              (wape(sample, 'prior'), wape(sample, 'forecast')))
    page = (ROOT/'template.html').read_text(encoding='utf8')
    (ROOT/'inventory.html').write_text(page.replace('/*ROWS*/', json.dumps(rows)), encoding='utf8')
    db.close()


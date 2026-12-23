"""Issuer-first discovery. Cache public filings on local SSD. No outcome data."""
from pathlib import Path
import re, requests, time, hashlib, json, sys, os
import pandas as pd
sys.path.insert(0,'pdfdeps')
import pymupdf
O=Path(os.environ['OUT'])
Z=Path('cninfo')
Z.mkdir(exist_ok=True)
p=dict(pageSize=30,column='szse',tabName='fulltext',searchkey='发行情况报告书',seDate='2026-07-01~2026-08-31',isHLtitle='true')
sess=requests.Session()
records=[]
page=1
while True:
    cache=Z/f'query{page}.json'
    if not cache.exists():
        r=sess.post('https://www.cninfo.com.cn/new/hisAnnouncement/query',data=dict(p,pageNum=page),timeout=20)
        r.raise_for_status()
        assert r.json()['announcements']
        cache.write_bytes(r.content)
        time.sleep(.5)
    data=json.loads(cache.read_bytes())
    for j in data['announcements']:
        title=re.sub('<.*?>','',j['announcementTitle'])
        date=int(j['adjunctUrl'].split('/')[1].replace('-',''))
        assert 20260701<=date<=20260831
        records.append(dict(code=j['secCode'],name=j['secName'],title=title,date=date,id=j['announcementId'],
            url='https://static.cninfo.com.cn/'+j['adjunctUrl'],query_time=cache.stat().st_mtime))
    if len(records)>=data['totalAnnouncement']:break
    page+=1
assert len(set(x['id'] for x in records))==len(records)==data['totalAnnouncement']
for i,row in enumerate(records):
    title=row['title']
    row['selected']=title.endswith('发行情况报告书') and '提示' not in title
    if not row['selected']:
        print('skip',row['name'],title)
        continue
    f=Z/(row['id']+'.pdf')
    try:
        if not f.exists():
            r=sess.get(row['url'],timeout=25)
            r.raise_for_status()
            assert r.content[:4]==b'%PDF'
            f.write_bytes(r.content)
            time.sleep(.55)
        row.update(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),fetch_time=f.stat().st_mtime)
        with pymupdf.open(f) as doc:
            pages=[p.get_text() for p in doc]
        f.with_suffix('.txt').write_text('\f'.join(pages))
        row['length']=sum(map(len,pages))
        print(i,row['date'],row['name'],row['length'])
    except Exception as err:
        print('failed',i,err)
pd.DataFrame(records).to_csv('filings.csv',index=False)

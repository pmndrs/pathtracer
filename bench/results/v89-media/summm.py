import json,re,sys,statistics as st
t=open(sys.argv[1]).read(); i=t.index('metrics: {'); m=json.JSONDecoder().raw_decode(t[i+9:])[0]
rows={}
for k,v in m.items():
    r=re.match(r'(\w+?)_moving_s(\d+)_f(\d+)_([\w-]+?)_(relmse|relbias|flip|excess|edge)$',k)
    if r: sc,_,f,arm,met=r.groups(); rows.setdefault((sc,int(f),arm,met),[]).append(v)
for sc in ('fog','cloud'):
    print('##',sc); print('| frame | arm | relMSE | relBias % | FLIP | excess |'); print('|---|---|---|---|---|---|')
    for f in (2,8,16,32):
        for arm in ('raw','svgf-all','svgf-split','rest-temporal'):
            g=lambda met:st.mean(rows[(sc,f,arm,met)]) if (sc,f,arm,met) in rows else float('nan')
            print(f"| {f} | {arm} | {g('relmse'):.5f} | {100*g('relbias'):+.2f} | {g('flip'):.4f} | {g('excess'):.4f} |")

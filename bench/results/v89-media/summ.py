import json, re, sys, statistics as st
# usage: summ.py log [static|moving]
txt = open(sys.argv[1]).read()
kind = sys.argv[2] if len(sys.argv) > 2 else 'static'
i = txt.index('metrics: {')
m = json.JSONDecoder().raw_decode(txt[i+9:])[0]
rows = {}
for k, v in m.items():
    r = re.match(r'(\w+?)_%s_s(\d+)_f(\d+)_([\w-]+?)_(relmse|relbias|flip|edge|flat|excess|flicker)$' % kind, k)
    if r:
        scene, seed, f, arm, met = r.groups()
        rows.setdefault((scene, int(f), arm, met), []).append(v)
        continue
    r = re.match(r'(\w+?)_%s_s(\d+)_([\w-]+?)_flicker$' % kind, k)
    if r:
        scene, seed, arm = r.groups()
        rows.setdefault((scene, 0, arm, 'flicker'), []).append(v)
arms = ['svgf-all','svgf-split','rest-temporal']
for scene in sorted({k[0] for k in rows}):
    print(f"## {scene}")
    print("| frame | arm | relMSE | vs svgf-split | relBias % (sd) | edge | flat |")
    print("|---|---|---|---|---|---|---|")
    for f in sorted({k[1] for k in rows if k[0]==scene and k[1]>0}):
        base = rows.get((scene,f,'svgf-split','relmse'))
        for arm in arms:
            mse = rows.get((scene,f,arm,'relmse'))
            if not mse: continue
            bias = rows[(scene,f,arm,'relbias')]
            sd = st.stdev(bias) if len(bias)>1 else 0
            ratio = st.mean(mse)/st.mean(base) if base else float('nan')
            e = rows.get((scene,f,arm,'edge')); fl = rows.get((scene,f,arm,'flat'))
            ex = rows.get((scene,f,arm,'excess'))
            print(f"| {f} | {arm} | {st.mean(mse):.5f} | {ratio:.2f}x | {100*st.mean(bias):+.2f} ({100*sd:.2f}) | {st.mean(e):.4f} | {st.mean(fl):.4f} |" + (f" excess {st.mean(ex):.4f}" if ex else ""))
    for arm in ['raw']+arms:
        fl = rows.get((scene,0,arm,'flicker'))
        if fl: print(f"flicker {arm}: {st.mean(fl):.4f}")

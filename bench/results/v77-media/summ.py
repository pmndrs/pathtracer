import json, re, sys, statistics as st
# usage: summ.py report.json [arm ...]
txt = open(sys.argv[1]).read()
i = txt.index('metrics: {')
m = json.JSONDecoder().raw_decode(txt[i+9:])[0]
arms = sys.argv[2:] or ['svgf-split']
rows = {}
for k, v in m.items():
    r = re.match(r'(\w+?)_static_s(\d+)_f(\d+)_([\w-]+?)_(relmse|relbias|flip|edge|flat)$', k)
    if not r: continue
    scene, seed, f, arm, met = r.groups()
    rows.setdefault((scene, int(f), arm, met), []).append(v)
for (scene, f, arm, met) in sorted(rows):
    pass
scenes = sorted({k[0] for k in rows})
for scene in scenes:
    for f in sorted({k[1] for k in rows if k[0] == scene}):
        for arm in arms:
            mse = rows.get((scene, f, arm, 'relmse'))
            bias = rows.get((scene, f, arm, 'relbias'))
            if not mse: continue
            sd = st.stdev(bias) if len(bias) > 1 else 0
            print(f"{scene:6s} f{f:3d} {arm:11s} relMSE {st.mean(mse):.5f}  relBias {100*st.mean(bias):+.2f}% (sd {100*sd:.2f}, n={len(bias)})")

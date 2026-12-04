#!/bin/bash
# P2.35 image study (driver; analysis: node bench/adapters/light-tree-study.ts): alias (pbrt) vs tree, megakernel and wavefront, hashed seeds, 1024 spp.
# References: NREF x 8192 spp alias renders. Correctness only (--no-lock --load-wait 0: never quote timings from it).
#   SCENES="lights-mix-lamps many-lights-64 many-lights-256" NREF=4 NSEED=6 bash bench/light-tree-study.sh
cd "$(dirname "$0")/.." || exit 1
hash() { node -e "let x=($1+1)>>>0; x^=x>>>16; x=Math.imul(x,0x21f0aaad)>>>0; x^=x>>>15; x=Math.imul(x,0x735a2d97)>>>0; x^=x>>>15; console.log((x>>>0)%1000000007)"; }
SCENES=${SCENES:-"lights-mix-lamps many-lights-64 many-lights-256"}
for sc in $SCENES; do
  for r in $(seq 1 ${NREF:-4}); do
    s=$(hash $((900 + r)))
    node bench/adapters/matrix.ts --renderers pt-megakernel --scenes $sc --spp 8192 --name p235-$sc-ref-r$r --load-wait 0 --no-lock --timeout 900000 --extra pt_light_selection=pbrt,pt_seed=$s 2>&1 | grep -E "PASS|FAIL" | cut -c1-200
  done
  for k in $(seq 1 ${NSEED:-6}); do
    s=$(hash $k)
    for sel in pbrt tree; do
      node bench/adapters/matrix.ts --renderers pt-megakernel --scenes $sc --spp 1024 --name p235-$sc-$sel-mk-s$k --load-wait 0 --no-lock --extra pt_light_selection=$sel,pt_seed=$s 2>&1 | grep -E "PASS|FAIL" | cut -c1-200
    done
  done
  s=$(hash 1)
  for sel in pbrt tree; do
    node bench/adapters/matrix.ts --renderers pt-wavefront --scenes $sc --spp 1024 --name p235-$sc-$sel-wf-s1 --load-wait 0 --no-lock --extra pt_light_selection=$sel,pt_seed=$s 2>&1 | grep -E "PASS|FAIL" | cut -c1-200
  done
done
echo STUDY-DONE

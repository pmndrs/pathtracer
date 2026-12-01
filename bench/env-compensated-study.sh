#!/bin/bash
# P2.8a item 2 image study (driver; analysis: PREFIX=p282e ARMS=importance,compensated node bench/adapters/light-guide-study.ts <scenes>):
# luminance importance sampling vs pbrt's compensated distribution (`pt_env=compensated`), megakernel and wavefront, hashed seeds, 1024 spp.
# Both are unbiased with MIS, so the means must agree (relBias within the standard error); the point is relMSE at equal spp. References: NREF x REFSPP spp
# importance renders. Correctness only (--no-lock --load-wait 0: never quote timings from it).
#   SCENES="env-sphere" NREF=3 REFSPP=4096 NSEED=5 bash bench/env-compensated-study.sh
cd "$(dirname "$0")/.." || exit 1
hash() { node -e "let x=($1+1)>>>0; x^=x>>>16; x=Math.imul(x,0x21f0aaad)>>>0; x^=x>>>15; x=Math.imul(x,0x735a2d97)>>>0; x^=x>>>15; console.log((x>>>0)%1000000007)"; }
SCENES=${SCENES:-"env-sphere"}
for sc in $SCENES; do
  for r in $(seq 1 ${NREF:-3}); do
    s=$(hash $((900 + r)))
    node bench/adapters/matrix.ts --renderers pt-megakernel --scenes $sc --spp ${REFSPP:-4096} --name p282e-$sc-ref-r$r --load-wait 0 --no-lock --timeout 900000 --extra pt_env=importance,pt_seed=$s 2>&1 | grep -E "PASS|FAIL" | cut -c1-200
  done
  for k in $(seq 1 ${NSEED:-5}); do
    s=$(hash $k)
    for sel in importance compensated; do
      node bench/adapters/matrix.ts --renderers pt-megakernel --scenes $sc --spp ${SPP:-1024} --name p282e-$sc-$sel-mk-s$k --load-wait 0 --no-lock --extra pt_env=$sel,pt_seed=$s 2>&1 | grep -E "PASS|FAIL" | cut -c1-200
    done
  done
  s=$(hash 1)
  for sel in importance compensated; do
    node bench/adapters/matrix.ts --renderers pt-wavefront --scenes $sc --spp ${SPP:-1024} --name p282e-$sc-$sel-wf-s1 --load-wait 0 --no-lock --extra pt_env=$sel,pt_seed=$s 2>&1 | grep -E "PASS|FAIL" | cut -c1-200
  done
done
echo STUDY-DONE

#!/bin/bash
# P2.35 guide-table image study (driver; analysis: node bench/adapters/light-guide-study.ts): alias vs guide-table light pick, megakernel and wavefront, hashed seeds, 1024 spp.
# Same selection probabilities, so the images must agree in distribution (mean and relMSE), not per pixel. References: NREF x REFSPP spp alias renders.
# Correctness only (--no-lock --load-wait 0: never quote timings from it).
#   SCENES="many-lights-64 many-lights-256 lights-mix-lamps" NREF=4 REFSPP=4096 NSEED=6 bash bench/light-guide-study.sh
# Sampler control (reuses the references of the full run; the guide's stratification only shows with a stratified sampler):
#   SAMPLER=pcg SCENES=many-lights-64 NSEED=6 bash bench/light-guide-study.sh   then   TAG=-pcg node bench/adapters/light-guide-study.ts many-lights-64
cd "$(dirname "$0")/.." || exit 1
hash() { node -e "let x=($1+1)>>>0; x^=x>>>16; x=Math.imul(x,0x21f0aaad)>>>0; x^=x>>>15; x=Math.imul(x,0x735a2d97)>>>0; x^=x>>>15; console.log((x>>>0)%1000000007)"; }
SCENES=${SCENES:-"many-lights-64 many-lights-256 lights-mix-lamps"}
for sc in $SCENES; do
  if [ -z "$SAMPLER" ]; then
  for r in $(seq 1 ${NREF:-4}); do
    s=$(hash $((900 + r)))
    node bench/adapters/matrix.ts --renderers pt-megakernel --scenes $sc --spp ${REFSPP:-4096} --name p235g-$sc-ref-r$r --load-wait 0 --no-lock --timeout 900000 --extra pt_light_sampler=alias,pt_seed=$s 2>&1 | grep -E "PASS|FAIL" | cut -c1-200
  done
  fi
  for k in $(seq 1 ${NSEED:-6}); do
    s=$(hash $k)
    for sel in alias guide; do
      node bench/adapters/matrix.ts --renderers pt-megakernel --scenes $sc --spp 1024 --name p235g-$sc-$sel${SAMPLER:+-$SAMPLER}-mk-s$k --load-wait 0 --no-lock --extra pt_light_sampler=$sel,pt_seed=$s${SAMPLER:+,pt_sampler=$SAMPLER} 2>&1 | grep -E "PASS|FAIL" | cut -c1-200
    done
  done
  s=$(hash 1)
  [ -z "$SAMPLER" ] && for sel in alias guide; do
    node bench/adapters/matrix.ts --renderers pt-wavefront --scenes $sc --spp 1024 --name p235g-$sc-$sel-wf-s1 --load-wait 0 --no-lock --extra pt_light_sampler=$sel,pt_seed=$s 2>&1 | grep -E "PASS|FAIL" | cut -c1-200
  done
done
echo STUDY-DONE

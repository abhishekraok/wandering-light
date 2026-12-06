#!/bin/bash
# Usage: ./run.sh <lib> [traced|plain]. Runs the lib's tests + doctests (pinned source in src-*), writes raw/<lib>.jsonl.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
LIB=$1; MODE=${2:-traced}
case $LIB in
  toolz) SRC=$D/src-toolz; TARGETS="toolz"; EXTRA="";;
  more_itertools) SRC=$D/src-more-itertools; TARGETS="tests more_itertools"; EXTRA="";;
  funcy) SRC=$D/src-funcy; TARGETS="tests funcy"; EXTRA="--with whatever==0.7";;
esac
mkdir -p $D/raw
PLUGIN=""; [ "$MODE" = traced ] && PLUGIN="-p tracer"
cd $SRC
systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 -- \
  env TRACE_LIB=$LIB TRACE_OUT=$D/raw/$LIB.jsonl PYTHONPATH=$D:$SRC \
  uv run --no-project --with pytest==8.3.4 $EXTRA python -m pytest -q -p no:cacheprovider $PLUGIN \
  --doctest-modules $TARGETS 2>&1 | tail -25

#!/bin/sh
# Build and verify every measurement in the ball-argmin paper.
# No dependencies beyond a C++20 compiler.  No data files.  No network.
#
#   sh run_all.sh            build, run, diff against the shipped references
#   sh run_all.sh --regen    rebuild the references from this machine
#
# Exit status 0 means every program reproduced its reference byte for byte.

CXX=${CXX:-c++}
FLAGS="-O3 -DNDEBUG -std=c++20"
REGEN=0
[ "$1" = "--regen" ] && REGEN=1

# program : which table or figure it produces
PROGS="geom factorial accounting theta_cross complete vols ablate heldout_theta fires ablate4 dist geom_w capcheck invar spur_five spur_fact spur_phi"

printf '%s\n' "----------------------------------------------------------------"
printf '%s\n' " ball-argmin reproduction suite"
printf ' compiler : %s\n' "$($CXX --version 2>&1 | head -1)"
printf ' flags    : %s\n' "$FLAGS"
printf '%s\n' "----------------------------------------------------------------"

pass=0; fail=0; failed=""
for p in $PROGS; do
    printf '%-16s ' "$p"
    if ! $CXX $FLAGS "$p.cpp" -o "$p.bin" 2>"$p.buildlog"; then
        printf 'BUILD FAILED  (see %s.buildlog)\n' "$p"
        fail=$((fail+1)); failed="$failed $p"; continue
    fi
    # geom_w writes its per-setting VNS detail to stderr; capture both streams
    ./"$p.bin" >"out_$p.txt" 2>"err_$p.txt"
    cat "err_$p.txt" >> "out_$p.txt"
    if [ "$REGEN" = "1" ]; then
        cp "out_$p.txt" "ref_$p.txt"; printf 'reference written\n'; pass=$((pass+1)); continue
    fi
    if [ ! -f "ref_$p.txt" ]; then
        printf 'NO REFERENCE SHIPPED\n'; fail=$((fail+1)); failed="$failed $p"; continue
    fi
    if diff -q "ref_$p.txt" "out_$p.txt" >/dev/null 2>&1; then
        printf 'PASS\n'; pass=$((pass+1))
    else
        printf 'DIFFERS  -->  diff ref_%s.txt out_%s.txt\n' "$p" "$p"
        fail=$((fail+1)); failed="$failed $p"
    fi
done

printf '%s\n' "----------------------------------------------------------------"
printf ' PASS %d   FAIL %d   of %d\n' "$pass" "$fail" "$((pass+fail))"
[ -n "$failed" ] && printf ' failed:%s\n' "$failed"
printf '%s\n' "----------------------------------------------------------------"
[ "$fail" -eq 0 ] || exit 1

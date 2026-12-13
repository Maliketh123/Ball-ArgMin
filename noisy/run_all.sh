#!/bin/sh
# Noisy-objective harness for the Ball-ArgMin paper.
# Builds and runs the five programs behind Tables noisy, noisebase, noisesens,
# noisetuned and the two robustness controls.  Requires only a C++20 compiler.
set -e
CXX=${CXX:-c++}
for f in noise_methods noise_sens noise_control noise_median noise_twobytwo noise_threshold noise_tuned; do
    echo "=== building $f"
    $CXX -O3 -std=c++20 -o "$f" "$f.cpp"
done
echo; echo "=== noise_methods  (Table: methods under the noisy evaluator)"
./noise_methods | tee out_methods.txt
echo; echo "=== noise_sens     (Table: schedule-constant sensitivity)"
./noise_sens | tee out_sens.txt
echo; echo "=== noise_control  (repeated-read control)"
./noise_control | tee out_control.txt
echo; echo "=== noise_median   (running mean vs running median)"
./noise_median | tee out_median.txt
echo; echo "=== noise_twobytwo (geometry crossed with the horizon rule)"
./noise_twobytwo | tee out_twobytwo.txt
echo; echo "=== noise_threshold (success threshold against noise level)"
./noise_threshold | tee out_threshold.txt
echo; echo "=== noise_tuned    (width and threshold sweep; slowest)"
SW=600 ./noise_tuned | tee out_tuned.txt
echo
echo "Rates are Monte Carlo estimates over a seeded mt19937_64 and"
echo "std::normal_distribution, whose variate sequence is not specified to agree"
echo "between standard libraries.  Compare against ref_*.txt within sampling error"
echo "(about two points at six hundred seeds), not byte for byte."

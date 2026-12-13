ball-argmin / VND paper -- reproduction and verification suite
=============================================================

Requirements: a C++20 compiler.  Nothing else.  No libraries, no data files,
no network, no Python.  Tested with GCC 13.3.0 and Apple Clang 17.0.0.

    sh run_all.sh

builds all twelve programs, runs each, and diffs its output against the
shipped reference.  "PASS 12  FAIL 0" means every number in the paper
reproduced byte for byte on your machine.  Any DIFFERS line names the two
files to compare.

On a Mac:  sh run_all.sh        (clang is the default c++)
To force a compiler:  CXX=g++-14 sh run_all.sh
To rebuild the references from your own machine:  sh run_all.sh --regen


WHICH PROGRAM PRODUCES WHICH TABLE
----------------------------------

ALREADY VERIFIED on GCC 13.3.0/x86-64 and Apple Clang 17.0.0/arm64:

  geom.cpp           Table 1  (five methods, all rows) and Table 5
                              (non-chain families, 20 instances each)
  factorial.cpp      Table 2  (the matched four-cell design)
  accounting.cpp     Table 6  (where the objective calls go)
  theta_cross.cpp    Table 11 (horizon threshold sweep, all families)
  heldout_theta.cpp  Table 10 (threshold on the randomised chains,
                              selection vs held-out half)
  complete.cpp       Table 8  (deception-removed control)
  vols.cpp           Table 9  (ball/shell volumes) + the R_max sweep
  ablate.cpp         Table 12 (correction-term ablation, continuous ball)

NEW -- run only on GCC/x86-64 so far.  THESE ARE THE ONES WORTH YOUR TIME:

  fires.cpp          Table 7  (horizon firing rate per cell, and the
                              disabled-rule comparison)
  ablate4.cpp        Table 13 (correction terms ablated in ALL FOUR cells)
  dist.cpp           Table 4  (full distributions and IQRs over the 20
                              randomised trap chains)
  geom_w.cpp         the VNS per-seed solve counts quoted in the Table 1
                              caption and in Section 4

SECOND CORRIDOR GENERATOR (Section 8, the out-of-sample test).  Also GCC only:

  spur.h             the generator itself (regular and randomised variants)
  invar.cpp          asserts the paper's four invariants on every spur-chain
                              variant, and prints where greedy stalls and the
                              escape distance r from there.  Run this first: if
                              an invariant fails, nothing downstream is valid.
  spur_five.cpp      Table 14 (five methods on the spur chain, r = 4..7, k =
                              8..256, plus the 20 randomised instances and the
                              per-instance win count)
  spur_fact.cpp      the four-cell factorial on the spur chain, quoted in
                              Section 8
  capcheck.cpp       the width-cap audit: the maximum width each cell actually
                              evaluates, and what changes if the cap is enforced
                              strictly (refuse) or as a clamp.  7 of 48 cells
                              evaluate above w_max=32 under the as-run code; the
                              clamp reproduces every published figure, and the
                              refusal changes exactly one (lattice d=3 L=12,
                              ball-continuous: 5830 -> FAIL).

  spur_phi.cpp       Corollary 1 evaluated at the spur chain's ascent vertex --
                              the numbers behind the claim that Phi predicts the
                              direction of the dependence on r but not the
                              magnitude of either effect


WHAT A FAILURE WOULD MEAN
-------------------------

The programs are deterministic and report objective-call counts, never
timings, so nothing here depends on your hardware's speed.  A difference
would mean a genuine cross-toolchain divergence in one of the generators.
The two known hazards have been dealt with and are worth knowing about:

  * std::shuffle is NOT specified to give the same permutation across
    libstdc++ and libc++, so the random near-regular and proximity
    generators use an explicit Fisher-Yates draw over the generator's raw
    output instead.  (This was a real bug caught earlier: Table 5 would not
    have reproduced on macOS without it.)

  * Random doubles are formed as gen() / 4294967296.0 from a raw 32-bit
    mt19937 output rather than through std::uniform_real_distribution,
    whose mapping is also unspecified across standard libraries.

If something does differ, the diff output is the useful thing to send back:
it names the instance and the cell.


NOTES
-----

geom_w.cpp is geom.cpp with the VNS seed counter exposed.  It prints the
main table to stdout and, to stderr, how many of the 20 fixed seeds
(9000-9019) each shake radius solved.  run_all.sh concatenates both streams
into out_geom_w.txt, so the reference covers both.

Wall time for the whole suite is a few minutes; geom.cpp, spur_five.cpp and
theta_cross.cpp are the slow ones because they sweep the baselines.

If you want to probe the out-of-sample result rather than just reproduce it, the
interesting knob is L in spur_chain(k, L, h): it sets the escape distance to
r = L+3 while holding the macro topology, the cell count and the gate height
fixed.  The paper's claim is that the ball's advantage rises monotonically in r
(1.19, 1.37, 1.52, 1.74 at r = 4,5,6,7).  Adding L = 5,6 to the loop in
spur_five.cpp extends that curve and is the single cheapest way to try to break
the finding.

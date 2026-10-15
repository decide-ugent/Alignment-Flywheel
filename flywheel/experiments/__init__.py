"""Empirical program for the Alignment Flywheel lifecycle paper.

Two suites, each aimed at an aspiration the paper states and does not yet
test:

    supply_chain   distributed correction. One violation found at one site
                   compiles into a small signed message that corrects a whole
                   fleet -- and the same channel is the fleet's largest
                   attack surface.

    portability    validity after a shift, measured against the adaptation
                   burden it cost, with a from-scratch control so that
                   "reused" can be distinguished from "relearned".

Both are proofs of concept. They run on the reference implementation rather
than on a purpose-built mock, and they are sized to be reproducible on a
laptop in minutes.
"""

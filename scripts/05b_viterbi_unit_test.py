#!/usr/bin/env python
"""
Tiny Viterbi unit test on a toy 2-state HMM.
Run:  python scripts/05b_viterbi_unit_test.py
Expect: best path [0,0,1,1,1,1]
"""
import sys, pathlib, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.viterbi import viterbi_log

def main():
    # 2 states, 6 timesteps
    log_A  = np.log(ensure_stochastic(params.A))
    log_pi = np.log(ensure_stochastic(params.pi))


    # fake log-likelihoods p(o_t | state)
    obs = np.log(np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.2, 0.8],
        [0.1, 0.9],
        [0.2, 0.8],
        [0.7, 0.3],
    ]))
    path = viterbi_log(obs, log_A, log_pi)
    print("Best path:", path.tolist())

if __name__ == "__main__":
    main()

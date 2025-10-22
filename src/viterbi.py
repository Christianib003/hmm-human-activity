import numpy as np

def viterbi_log(obs_logprob: np.ndarray, log_A: np.ndarray, log_pi: np.ndarray) -> np.ndarray:
    """
    obs_logprob: (T, N) log p(o_t | state i)
    log_A: (N, N) log transition probs
    log_pi: (N,) log initial probs
    returns: best path indices of shape (T,)
    """
    T, N = obs_logprob.shape
    delta = np.zeros((T, N))
    psi = np.zeros((T, N), dtype=int)

    delta[0] = log_pi + obs_logprob[0]
    for t in range(1, T):
        # broadcast add: previous delta + transition
        scores = delta[t-1][:, None] + log_A
        psi[t] = np.argmax(scores, axis=0)
        delta[t] = scores[psi[t], np.arange(N)] + obs_logprob[t]
    # backtrack
    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(delta[-1])
    for t in range(T-2, -1, -1):
        path[t] = psi[t+1, path[t+1]]
    return path

import numpy as np
from scipy import stats

groups = {
    'vote': [[2068, 2019, 1921, 1992], [2013, 2074, 1925, 1988], [2038, 2085, 1923, 1954]],
    'mcts': [[2061, 2008, 1928, 2003], [2009, 2071, 1933, 1987], [2040, 2077, 1930, 1953]],
    'conf': [[2001, 2057, 1987, 1955]],
}
for name, segs in groups.items():
    arr = np.array(segs, dtype=float)
    n_per = 2000
    ranks = arr / n_per
    grand = ranks.mean()
    flat = ranks.flatten()
    n = len(flat)
    se = flat.std(ddof=1) / np.sqrt(n)
    t = (grand - 2.5) / se
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    ci = (grand - 1.96 * se, grand + 1.96 * se)
    sig = 'YES' if ci[1] < 2.5 else 'NO'
    print('%s: n_seats=%d grand_rank=%.4f SE=%.4f t=%.3f p=%.6f CI=[%.4f,%.4f] sig=%s' % (
        name, n, grand, se, t, p, ci[0], ci[1], sig))

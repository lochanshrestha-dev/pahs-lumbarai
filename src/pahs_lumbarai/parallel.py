"""A process pool with a progress bar, falling back to a plain loop."""
from multiprocessing import Pool


def pool_map(fn, jobs, workers: int):
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **k):
            return x
    if workers > 1:
        with Pool(workers) as pool:
            return list(tqdm(pool.imap(fn, jobs, chunksize=4), total=len(jobs), mininterval=20))
    return [fn(j) for j in tqdm(jobs, mininterval=20)]

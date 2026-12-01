"""Run me:  python run.py s2 spawn      (or: python -m lab.s2.demo_spawn)

Under `spawn`, every child re-imports this module. Anything at module level that starts a
pool would run again in each child, so the pool is created only under the __main__ guard.
The start method is still "spawn".
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor


def square(x):
    return x * x


def main():
    mp.set_start_method("spawn", force=True)
    print(f"pid {os.getpid()} starting a pool")
    with ProcessPoolExecutor(2) as pool:
        print(list(pool.map(square, range(8))))


if __name__ == "__main__":
    main()

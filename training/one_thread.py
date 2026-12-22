import os

# we already run one process per cpu core. if numpy and torch start their own threads on top,
# they fight over the cores and everything gets much slower. has to be imported before numpy
for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(name, "1")

"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import resource

SEG_TASKS = ("total", "body", "trunk_cavities", "pleural_pericard_effusion", "abdominal_muscles")


VIS_MIN = 0.10


SIGMA_MM = 1.0


EXTREM_MM = 2.0


DOME_MM = 10.0


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

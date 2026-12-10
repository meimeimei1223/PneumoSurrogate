"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import json

W = None


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)

"""Apply the rigid map fitted on 10 landmarks to every observed coordinate."""
import numpy as np
VERSION = '20261230-l5-rigid10-pcr-xyz'
def transform(x, rotation, translation):
    if translation.shape != rotation.shape[:-1]:
        raise ValueError("Expected one xyz translation per rotation")
    a = x @ rotation + translation[..., None, :]
    return a.reshape(*a.shape[:-2], -1)

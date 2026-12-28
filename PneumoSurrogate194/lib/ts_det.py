"""Run TotalSegmentator with cuDNN benchmarking disabled and deterministic kernels requested. Unsupported operations emit warnings."""


import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)


from totalsegmentator.config import setup_nnunet  # noqa: E402

setup_nnunet()
import nnunetv2.inference.predict_from_raw_data as _p  # noqa: E402

_orig_init = _p.nnUNetPredictor.__init__


def _init(self, *a, **k):
    _orig_init(self, *a, **k)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


_p.nnUNetPredictor.__init__ = _init

from totalsegmentator.bin.TotalSegmentator import main  # noqa: E402

if __name__ == "__main__":
    print("[ts_det] cudnn.deterministic=%s benchmark=%s CUBLAS_WORKSPACE_CONFIG=%s deterministic_algorithms=%s"
          % (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
             torch.are_deterministic_algorithms_enabled()), flush=True)
    sys.argv[0] = "TotalSegmentator"
    sys.exit(main())

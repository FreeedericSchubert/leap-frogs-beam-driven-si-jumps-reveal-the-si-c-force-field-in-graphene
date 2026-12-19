"""mace_run_train with the one torch function mace-torch 0.3.16 needs and the Curta module (torch 2.1.2) lacks
(copy of the SAC wrapper ml/al/mace_train.py). Same arguments as mace_run_train (cluster/ft_train.sbatch)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "lib"))
import paths  # noqa: E402  (stage folders on sys.path; working directory = ff22/results)
import torch

if not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = torch._dynamo.is_compiling

from mace.cli.run_train import main  # noqa: E402

main()

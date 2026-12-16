#!/bin/bash
# Fine-tune MACE-MP-0 medium on the DFT single points (ft/train.extxyz, ft/e0s.txt from ft_data.py collect).
# Same setup as the SAC fine-tuning (~/sac_dft/al/train.sh): naive fine-tuning (one level of theory, only C and Si),
# E0s = MP-0 E0s shifted to the CP2K energy zero, 10 % validation frames, EMA, float32. Forces weighted 100, energies 10
# (the threshold is an energy barrier, so energies count more than in the SAC runs).
# Output: ft/models/mh3_ft.model (and _compiled), logs in ft/models/logs.   Submit from ~/mh3_ff22: sbatch curta/ft_train.sbatch
# scavenger is preemptible: a preempted job is requeued and resumes from the last checkpoint (--restart_latest).
#SBATCH --job-name=mh3_ft
#SBATCH --partition=gpu,scavenger
#SBATCH --qos=standard
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
module purge
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1 ASE/3.23.0-gfbf-2023a
source "$HOME/sac_dft/mace_test/venv/bin/activate"  # mace-torch 0.3.16 venv of the SAC MACE work
cd "$HOME/mh3_ff22"
export OMP_NUM_THREADS=4
set -e
nvidia-smi -L
python ft_train.py --name=mh3_ft --seed=${SEED:-0} \
    --foundation_model=medium --multiheads_finetuning=False \
    --train_file=ft/train.extxyz --valid_fraction=0.1 $( [ -f ft/test.extxyz ] && echo --test_file=ft/test.extxyz ) \
    --energy_key=REF_energy --forces_key=REF_forces --E0s="$(cat ft/e0s.txt)" \
    --loss=weighted --energy_weight=10.0 --forces_weight=100.0 \
    --lr=0.005 --batch_size=4 --valid_batch_size=8 --max_num_epochs=200 --patience=30 \
    --ema --ema_decay=0.99 --amsgrad --default_dtype=float32 --device=cuda \
    --model_dir=ft/models --checkpoints_dir=ft/models/ckpt --results_dir=ft/models/results --log_dir=ft/models/logs \
    --restart_latest --save_cpu

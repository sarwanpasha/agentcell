#!/bin/bash
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
# One channel of one run on its own GPU node: train (resumes from the last checkpoint), then embed
# every checkpoint. Submit with
#   sbatch -A <allocation> -t <limit> --export=ALL,RUN=c400_s3,CH=DAPI,WEAK=compound,EPOCHS=400,SEED=3,SAVEFREQ=50 node_train1.sbatch
W=$SCRATCH/agentcell_work; S=$W/setup_files; cd $W
module load python3 2>/dev/null; export LD_LIBRARY_PATH=$(dirname $(dirname $(which python3)))/lib:${LD_LIBRARY_PATH:-}
# Resuming loads a full training checkpoint, which PyTorch >= 2.6 refuses by default.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OUTBASE=$W/runs/rev/$RUN GPU=0 TRAIN_DIR=$W/runs/rev/$RUN/train_${CH}_${WEAK}
mkdir -p $TRAIN_DIR; echo "$$ batch" > $TRAIN_DIR/STARTED
bash $S/sb_train.sbatch && bash $S/sb_embed.sbatch

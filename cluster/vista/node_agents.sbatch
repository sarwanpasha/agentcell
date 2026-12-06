#!/bin/bash
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
# Runs the agent runs listed in SPEC (lines NAME|FLAGS) on this node's GPU. Submit with
#   sbatch -A <allocation> -t <limit> --export=ALL,SPEC=<file> node_agents.sbatch
W=$SCRATCH/agentcell_work; S=$W/setup_files; cd $W
# Batch jobs do not inherit the login environment: make the Python shared library visible.
module load python3 2>/dev/null; export LD_LIBRARY_PATH=$(dirname $(dirname $(which python3)))/lib:${LD_LIBRARY_PATH:-}
source $S/env.sh
python $S/agent_runner.py $SPEC --gpus 0 --per-gpu 3

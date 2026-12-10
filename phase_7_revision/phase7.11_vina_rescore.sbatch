#!/usr/bin/env bash
#SBATCH --job-name=vina_rescore
#SBATCH --partition=nodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=0-01:00:00  # 252 single-pose scorings, no search
#SBATCH --account=chem-data-2023  # REQUIRED, job won't run without it
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=om894@york.ac.uk
#SBATCH --output=%x-%j.log
#SBATCH --error=%x-%j.err

# Rescores every water-refined HADDOCK pose with AutoDock Vina, answering
# reviewer comment 3 without re-running a docking search. CPU only and short,
# because --score_only evaluates a pose rather than searching for one.
#
#   sbatch phase7.11_vina_rescore.sbatch
#
# ONE-TIME SETUP, on a login node, which has internet where compute nodes do not:
#
#   python -m venv ~/vinaenv && source ~/vinaenv/bin/activate
#   pip install openbabel-wheel numpy scipy biopython
#   curl -L -o ~/vinaenv/bin/vina \
#     https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v1.2.5/vina_1.2.5_linux_x86_64
#   chmod +x ~/vinaenv/bin/vina
#   ~/vinaenv/bin/vina --version     # should print 1.2.5
#
# The Vina binary is the official static Linux release, so nothing is compiled.
# Expects the repo tree, with docking/haddock_runs/*.tgz and results/ present.

set -e

module purge
module load Python/3.11.3-GCCcore-12.3.0
source ~/vinaenv/bin/activate

vina --version
obabel -V

python phase7.11_vina_rescore.py

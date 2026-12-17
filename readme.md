# CryoDiff Installation Guide

This guide describes how to set up the environment required to run CryoDiff.

## 1. Create a Conda Environment

Create and activate a Python environment:

```bash
conda create -n cryodiff python=3.8.13
conda activate cryodiff
```

## 2. Install PyTorch

```bash
pip install torch==1.13.1
```

## 3. Install Dependencies

```bash
pip install timm==1.0.8
pip install scipy
pip install mrcfile
pip install loguru
pip install biopython
pip install einops
pip install matplotlib
pip install psutil
pip install pyhmmer
pip install joblib
```
## 4. Install Chimera

Download and install Chimera from https://www.cgl.ucsf.edu/chimera/download.html.

Verify the installation by running the following command:

```bash
chimera --version
```

# CryoDiff Usage Guide

This guide describes how to use CryoDiff to enhance a given cryo-EM reconstruction map and to estimate its voxel-wise uncertainty (pMDD).
## 1. Activate the Conda Environment

```bash
conda activate cryodiff
```
## 2. Change Directory to the Input Directory

```bash
cd /path/to/input/cryodiff
```

## 3. Run CryoDiff

```bash
python /path/to/cryodiff/predict.py --pmdd --res 3.3 --map_file /path/to/input/reconstruction_map.mrc --pdb_id out_file_prefix --out_dir /path/to/output/directory
```
The `--pmdd` option is used to specify if CryoDiff will output the pMDD map for the enhanced map.
The `--pdb_id` option is used to specify the prefix of the output enhanced map file.
The `--out_dir` option is used to specify the directory to store the output files.

## 4. Run ModelAngelo using CryoDiff Output

The python file `build.py` can be used to run ModelAngelo on the output of CryoDiff:
```bash
python /path/to/cryodiff/build.py -v /path/to/output/directory/out_file_prefix.ccp4 -pf /path/to/input/protein_fasta_file.fasta -o /path/to/output/directory/
```
The command-line arguments follow the same conventions as those used in the ModelAngelo command-line interface.
The current version of ModelAngelo only supports protein modeling, but we will add support for nucleic acid modeling in the future.

## 5. Run an example (PDB:8JRV)
```bash
python /path/to/cryodiff/run_example.py
```
This command will download the PDB 8JRV from the RCSB PDB and run CryoDiff and ModelAngelo on it. The output files will be stored in the `example/output_cryodiff` and `example/output_modelangelo` directories.
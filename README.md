# The Global Fluxes of Iron from Lithosphere to Technosphere

This repository contains the data, source code, Jupyter notebooks, and outputs used in our study on global iron flows from extraction to in-use stocks. It provides all materials needed to reproduce the analyses and visualizations presented in the manuscript.

> **Data availability:** This repository includes only publicly available data, and only smaller files. Data that are not publicly available and large files are not included.

## Contents

- **src/** – Source code for data processing, modeling, and analysis  
- **data/output/** – Cleaned and formatted datasets ready for analysis  
- **data/netcdf/** – Final outputs in NetCDF format  
- **data/plot/** – Generated plots and figures  
- **data/atlas/** – Selected SESAME Human-Earth Atlas (Faisal et al., 2025) datasets used in this study  

## Usage

1. Explore the Jupyter notebooks to follow the full analysis workflow.  
2. Run the scripts in `src/` to reproduce data processing, modeling, and figures.  
3. Check `data/netcdf/` for the final outputs in NetCDF format.  

## Notes

- All files required to reproduce the figures and results in the manuscript are included.  
- Python and Jupyter are required to run the notebooks.  

## Installation and Demo

You need Git, [Git LFS](https://git-lfs.com), and either `conda` or `mamba`. Both `mamba` and `conda` are included in [Miniforge](https://github.com/conda-forge/miniforge).

**1. Clone the repository**

```bash
git clone https://github.com/A2Faisal/FeFlow.git
cd FeFlow
```

**2. Create the environment** with `mamba` (recommended):

```bash
mamba env create -n feflow -f environment.yml
```

or with `conda`:

```bash
conda env create -n feflow -f environment.yml
```

Then activate it:

```bash
conda activate feflow
```

With `conda`, the installation may appear to stay at `Collecting package metadata`. If this happens, press `Ctrl+C` and use the `mamba` command instead. Warnings such as `Using .* with relational operator is superfluous and deprecated` are not errors.

**3. Download the data files with Git LFS**

The NetCDF (`.nc`) files are stored with Git LFS:

```bash
git lfs install
git lfs pull
```

**4. Run the demo**

```bash
cd demo
python iron_demo.py
```

The demo reads from `demo/data/` and saves its results to `demo/output/`. It has four parts:

1. Dasymetric mapping of iron ore extraction
2. Net iron flux map (extraction minus in-use)
3. Gravity model and flow network, with weighted validation
4. Downscaling of projected crude steel from regions to countries

Some maps open in a window, and the script continues after you close it. To run without windows (macOS or Linux):

```bash
MPLBACKEND=Agg python iron_demo.py
```

The figures are still saved. A full run without windows took about 3 minutes on macOS with Python 3.11.

## Contact
For questions or inquiries about this project, please contact [abdullah-al.faisal@mail.mcgill.ca](mailto:abdullah-al.faisal@mail.mcgill.ca) or [maxwell.kaye@mail.mcgill.ca](mailto:maxwell.kaye@mail.mcgill.ca).

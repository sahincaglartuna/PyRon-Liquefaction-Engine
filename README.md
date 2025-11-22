# PyRon-Liquefaction-Engine
Python engine for 3D spatially variable probabilistic liquefaction analysis using GRF and Monte Carlo simulation.
# PyRön Liquefaction Engine

**Probabilistic Evaluation of Earthquake-Induced Soil Liquefaction Using 3D Spatial Variability Modeling and Performance-Based Design**

The **PyRön Liquefaction Engine** implements:

- 3D Gaussian Random Field (GRF) generation for SPT-based soil resistance (N₁,₆₀f)
- Monte Carlo simulation of the Liquefaction Potential Index (LPI)
- Spatial mapping of mean LPI, variance, percentiles, and probability of liquefaction P(Liq)
- Comparison of liquefaction hazard between two design earthquake levels (e.g., DD-3 vs DD-2)
- Empirical fragility curve construction for multiple LPI thresholds
- Seismic risk density evaluation via fragility–hazard convolution

The implementation follows the Appendix A equations and SPT-based triggering procedure consistent with Seed & Idriss (1982), Liao & Whitman (1986), Iwasaki et al. (1982), and Youd et al. (2001).

---

## 1. Repository Contents

- `full.script.py`  
  Main Python script implementing the PyRön Liquefaction Engine:
  - GRF generation for N₁,₆₀f
  - LPI computation
  - Spatial hazard mapping
  - Fragility curve construction
  - Risk density calculation

- `example_data/` *(optional)*  
  - Placeholder for example input datasets (if provided in future updates).

- `outputs_field_variance/` *(auto-generated)*  
  - Directory where LPI maps, variance and P(Liq) arrays are saved as `.npy` files.

- `comparison_outputs/` *(auto-generated)*  
  - Directory where DD-3 vs DD-2 comparison maps and DSI transition summaries are stored.

---

## 2. Software Requirements

The code is written in **pure Python** using only widely available open-source libraries.

Tested with:

- Python 3.9+  
- Required packages:
  - `numpy`
  - `matplotlib`
  - `gstools`

You can install the dependencies via:

```bash
pip install numpy matplotlib gstools

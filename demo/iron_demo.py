"""
iron_demo.py — quick, self-contained walkthrough of the FeFlow methods.

Everything reads from ./data and writes to ./output, both relative to this
file's own location — clone the repo, `cd demo`, `python iron_demo.py`,
no path editing required.

Three demos, each a few seconds to a couple of minutes:

  1. Dasymetric mapping    — spread country-level iron ore extraction onto
                              the grid using a mine-capacity surrogate.
  2. Net Fe flux map       — combine extraction, production and end-use
                              netCDFs into one diagnostic map.
  3. Gravity + IPF network — fit a PPML gravity model with country fixed
                              effects on bilateral trade, build a grid-cell
                              kernel from it, balance the kernel to the
                              observed source/sink marginals (IPF), and
                              validate the resulting flows against held-out
                              bilateral data, then apply it to the raw
                              rescaled grid for the flow network map. This is
                              the current modeling core (FlowNetwork.py).

Demo 3 is capped (IPF iterations, edges drawn) to stay quick;
see the full pipeline notebooks in src/ for the production settings.
"""

import numpy as np
import pandas as pd
import xarray as xr
from FlowNetwork import FlowNetwork
import sesame as ssm
from pathlib import Path


ROOT = Path(__file__).resolve().parent
data_dir = ROOT / "data"
output_path = ROOT / "output"
output_path.mkdir(exist_ok=True)


# ============================================================================
print("Demo 1: Dasymetric Mapping — Gridding Iron Ore Extraction (2021-2022)")
print("--------------------------------------------------------------------------")
# ============================================================================

df = pd.read_csv(data_dir / "iron_ore_merged_v2.csv")
df["year"] = pd.to_datetime(df["year"])
df = df[(df["year"].dt.year >= 2021) & (df["year"].dt.year <= 2022)]
df["iron_ore"] = df["iron_ore"] * 1e6
df = df.dropna(subset=["iron_ore"])

# Spatial surrogate: mine CAPACITY (tonnes/year per grid cell), built from
# GEM + ICMM + USGS mine locations — heavier mines pull more of a country's
# extraction total than a same-count but smaller operation would.
ds_mine = xr.open_dataset(data_dir / "iron_mines.nc")

source = (
    "Disaggregated UNEP IRP Global Material Flows Database. (1970-2019).\n"
    "British Geological Survey. (1970-2022). World Mineral Statistics Dataset.\n"
    "USGS Iron Ore Statistics and Information (1998-2021).\n"
    "World Steel Association (1998-2021)."
)

years = sorted(df["year"].unique())
dataset_list = []
for time in years:
    print(f"  Year: {time.year}")
    df_filtered = df[df["year"] == time].reset_index()
    ds = ssm.table_2_grid(
        surrogate_data=ds_mine, surrogate_variable="iron_ore_capacity",
        tabular_column="iron_ore", tabular_data=df_filtered,
        variable_name="iron_ore", long_name="Iron Ore Extraction",
        units="g m-2 y-1", source=source, time=time,
        normalize_by_area=True, verbose=True,
    )
    dataset_list.append(ds)

merged_ds = xr.merge(dataset_list)
merged_ds.to_netcdf(output_path / "demo_L.iron_ore.2021-2022.a.nc")
print(merged_ds)
print(f"Saved: {output_path / 'demo_L.iron_ore.2021-2022.a.nc'}")


# ============================================================================
print("\nDemo 2: Net Fe Flux Map (Extraction - End-Use)")
print("--------------------------------------------------------------------------")
# ============================================================================

end_use_stocks = xr.open_dataset(data_dir / "T.iron_enduse.2000-2016.a.nc")[["stock_total"]]
end_use_flux = end_use_stocks.diff(dim="time")
end_use_flux["time"] = end_use_stocks["time"].isel(time=slice(1, None))
end_use_flux.attrs["units"] = "g m-2 y-1"

iron_ore_extraction = xr.open_dataset(data_dir / "L.iron_ore.2000-2022.a.nc").sel(
    time=slice("2000-01-01", "2016-01-01"))
crude_steel_production = xr.open_dataset(data_dir / "T.steel.2000-2022.a.nc").sel(
    time=slice("2000-01-01", "2016-01-01"))

thres = 1
extraction_flux = iron_ore_extraction["iron_metal"].mean(dim="time")
production_flux = crude_steel_production["crude_steel"].mean(dim="time")
# ~97% Fe content in steel; remaining 2-3% is carbon and other trace elements.
enduse_flux = (end_use_flux["stock_total"] * 0.97).mean(dim="time")
enduse_flux = enduse_flux.where(enduse_flux > thres, np.nan)

net_flux = extraction_flux.fillna(0) - enduse_flux.fillna(0)
net_flux = net_flux.where(net_flux != 0, np.nan)

net_flux_ds = net_flux.to_dataset(name="net_flux")
net_flux_ds.attrs["long_name"] = "Net Iron Flow: (Extraction - End-Use)"
net_flux_ds.attrs["units"] = "gFe m-2 y-1"

ssm.plot_map(
    dataset=net_flux_ds, variable="net_flux", color="RdYlBu_r",
    vmin=-100, vmax=100, extend_min=True, extend_max=True,
    title="Net Iron Flux: (Extraction - End-Use)", label="gFe m-2 y-1",
    levels=10, out_bound=False, remove_ata=True,
    output_dir=output_path, filename="demo_Net_Fe_Flux_ex_2_end.pdf",
)
print(f"Saved: {output_path / 'demo_Net_Fe_Flux_ex_2_end.pdf'}")


# ============================================================================
print("\nDemo 3: Gravity Model + IPF Flow Network — Stage 1 (Extraction -> Production, 2016)")
print("--------------------------------------------------------------------------")
# ============================================================================
# Current modeling core: fit a PPML gravity model with exporter/importer
# fixed effects on country-level bilateral trade, project it onto a grid-cell
# kernel, balance that kernel to the observed source/sink marginals via IPF,
# then validate the resulting bilateral flows against held-out data.
#
# Capped for a quick demo run: 8 training years (not the full record), IPF
# capped at 200 iterations (it stops early on convergence regardless), and
# the map draws only the top edges by weight.

adj_grid_path    = str(data_dir / "L.T.iron_flows.2008-2016_zanchored_full.a.nc")
raw_grid_path    = str(data_dir / "L.T.iron_flows.2000-2016.raw_rescaled_full.a.nc")
json_path        = str(data_dir / "grouped_region.json")
train_csv        = str(data_dir / "iron_io_stage1_train.csv")
val_csv          = str(data_dir / "iron_io_stage1_val.csv")
controls_csv     = str(data_dir / "gravity_controls_stage1_grouped_full_v2.csv")

train_years = list(range(2008, 2015))   # 2008-2014; 2015-2016 held out
test_year   = 2016

# Fit on the Z-matrix bilateral data. Winning specification: CEPII population-
# weighted distance (distwces), domestic flows kept, exporter + importer FE.
print("Fitting country-level PPML gravity model (exporter + importer FE)...")
fn_train = FlowNetwork(adj_grid_path, "source_1_adj", "sink_1_adj", time="2008-01-01")
fn_train.fit_country_ppml_train(
    bilateral_csv_path=train_csv,
    train_years=train_years,
    controls_csv_path=controls_csv,
    flow_col="tonnes",
    distance_col="distwces",
    drop_domestic=False,
    verbose=True,
)

# ── Validation: bilateral-adjusted grid (marginals consistent with the Z-matrix)
print(f"\nBuilding the {test_year} validation kernel (bilateral-adjusted grid)...")
fn_val = FlowNetwork(adj_grid_path, "source_1_adj", "sink_1_adj", time=test_year, verbose=True)
fn_val.country_ppml_results = fn_train.country_ppml_results
fn_val.country_ppml_params = fn_train.country_ppml_params

kernel_val = fn_val.build_grid_kernel_from_ppml(
    year=test_year,
    include_fixed_effects=False,
    country_to_grouped_region=json_path,
    distance_source="grid",
    trade_tariff_path=controls_csv,   # without this the tariff term is exp(0) = 1
    exporter_col="exp_ISO3",
    importer_col="imp_ISO3",
    tariff_col="tariff",
    verbose=True,
)

print("\nBalancing the kernel to source/sink marginals (IPF)...")
fn_val.balance_kernel_to_marginals(kernel=kernel_val, max_iters=200, tol=1e-6, verbose=True)
fn_val.truncate_flow(min_flow=10, verbose=True)
fn_val.bilateral_flow(test_year, json_path)

print("\nValidating against held-out bilateral trade data...")
# validate_bilateral returns the per-corridor table (raw_tonnes/pred_tonnes) that
# plot_weighted_validation needs; no output_dir/filename here so the unweighted
# dyad scatter is not written -- only the weighted plot is saved.
df_val, metrics = fn_val.validate_bilateral(
    val_csv, year=test_year, column="tonnes", x_log=True, y_log=True,
    title="Demo: Stage 1 Bilateral Fe Extraction to Production",
    x_label="Recorded Fe flow (log10 tonnes)", y_label="Modelled Fe flow (log10 tonnes)",
    xmax=9, ymax=9, show_factor_bands=True,
)
fn_val.plot_weighted_validation(
    df_val, title="Demo: Stage 1 Global Fe Flow Data Comparison",
    output_dir=output_path, filename=f"demo_weighted_validation_s1_{test_year}.pdf",
)

# ── Application: raw satellite grid, source rescaled to match sink per year ─
# Source (extraction) and sink (production) come from independent datasets, so
# source_1_rescaled is the raw extraction scaled to the sink total. This is the
# grid used for the production flow network.
print(f"\nApplying the fitted model to the raw rescaled grid ({test_year})...")
fn_s1 = FlowNetwork(raw_grid_path, "source_1_rescaled", "sink_1", time=test_year, verbose=True)
fn_s1.country_ppml_results = fn_train.country_ppml_results
fn_s1.country_ppml_params = fn_train.country_ppml_params

kernel_s1 = fn_s1.build_grid_kernel_from_ppml(
    year=test_year,
    include_fixed_effects=False,
    country_to_grouped_region=json_path,
    distance_source="grid",
    trade_tariff_path=controls_csv,
    exporter_col="exp_ISO3",
    importer_col="imp_ISO3",
    tariff_col="tariff",
    verbose=True,
)
fn_s1.balance_kernel_to_marginals(kernel=kernel_s1, max_iters=200, tol=1e-6, verbose=True)
fn_s1.truncate_flow(min_flow=10.0, verbose=True)

# Only the top edges are drawn and bezier steps are cut -- the map is the
# slowest step, and the figure is readable with far fewer edges.
fn_s1.plot_network_map(
    title=f"Demo: Fe Extraction to Production, {test_year} (Top 300 Edges)",
    radius=3, color="orangered",
    bins=[1, 15, 30, 60, 100, np.inf], labels=["<15", "15-30", "30-60", "60-100", ">100"],
    num_edges=300, edge_alpha=0.4, edge_cmap="inferno", steps=10,
    min_lw=0.01, max_lw=0.5, lw_scale="log", flow_alpha=True, min_alpha=0.05,
    plot_style="bezier", curvature=0.25,
    output_dir=output_path, filename=f"demo_network_map_s1_{test_year}.png",
)

fn_s1.mass_displacement(output_dir=output_path, filename=f"demo_mass_displacement_s1_{test_year}.nc")

print(f"\nAll demo outputs saved to {output_path}")

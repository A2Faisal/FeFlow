import os
import sys
import time
import numpy as np
import pandas as pd
import xarray as xr
import sesame as ssm
from FlowNetwork import FlowNetwork

raw_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'raw/')
output_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'output/')
plot_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'plot/')
netcdf_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'netcdf/')

# ---- 0. Which group to run, given on the command line: hist (2000 and 2016), ssp1, ssp2, ssp3 or ssp5
group = sys.argv[1]
print("group:", group)

def get_ssp_tariff_path(all_tariffs_csv, ssp, tmp_dir):
    """Slice the master tariff CSV down to one SSP and write it to a small per-SSP CSV, to pass as trade_tariff_path."""
    df = pd.read_csv(all_tariffs_csv)
    sub = df[df['SSP'] == ssp][['exp_ISO3', 'imp_ISO3', 'year', 'tariff']]
    out_path = os.path.join(tmp_dir, f"tariff_scenario_{ssp}.csv")
    sub.to_csv(out_path, index=False)
    return out_path

# ---- 1. Paths
json_path = output_path + "grouped_region.json"
proj_file = netcdf_path + "L.T.iron_model_proj.all_SSPs.2020-2100.a.nc"
grid_hist = netcdf_path + "L.T.iron_flows.2000-2016.raw_rescaled_full.a.nc"
controls_s1 = output_path + "gravity_controls_stage1_grouped_full_v2.csv"
controls_s2 = output_path + "gravity_controls_stage2_grouped_full_v2.csv"
controls_s1_2000 = output_path + "gravity_controls_stage1_grouped_full_v2_with2000.csv"
controls_s2_2000 = output_path + "gravity_controls_stage2_grouped_full_v2_with2000.csv"
tariffs_s1 = output_path + "future_tariff_scenarios_all_ssps_s1.csv"
tariffs_s2 = output_path + "future_tariff_scenarios_all_ssps_s2.csv"
hist_totals_file = output_path + "flow_totals_hist.csv"

# ---- 2. Base style, taken from the 2016 map
BASE_MIN_LW = 0.001
BASE_MAX_LW = 0.01
BASE_MIN_ALPHA = 0.01
BASE_EDGE_ALPHA = 0.2

# ---- 2b. Fit the gravity model once per stage, on the original controls (same coefficients for 2000, 2016 and the futures)
fn_train_s1 = FlowNetwork(
    netcdf_path + 'L.T.iron_flows.2008-2016_zanchored_full.a.nc',
    'source_1_adj', 'sink_1_adj', time='2008-01-01',
)
fn_train_s1.fit_country_ppml_train(
    bilateral_csv_path = output_path + 'iron_io_stage1_train.csv',
    train_years        = list(range(2008, 2017)),
    controls_csv_path  = controls_s1,
    flow_col           = 'tonnes',
    distance_col       = 'distwces',
    drop_domestic      = False,
    verbose            = True,
)

fn_train_s2 = FlowNetwork(
    netcdf_path + 'L.T.iron_flows.2008-2016_zanchored_full.a.nc',
    'source_2_adj', 'sink_2_adj', time='2008-01-01',
)
fn_train_s2.fit_country_ppml_train(
    bilateral_csv_path = output_path + 'iron_io_stage2_train.csv',
    train_years        = list(range(2008, 2017)),
    controls_csv_path  = controls_s2,
    flow_col           = 'tonnes',
    distance_col       = 'distwces',
    drop_domestic      = False,
    verbose            = True,
)

# ---- 3. The runs of this group, for both stages
# (stage, name, grid file, source var, sink var, year, tariff file, fitted model, plot title)
# hist = 2000 and 2016 on the raw rescaled grid. 2016 reads the original controls file, 2000 reads the with2000 file (2001 tariffs)
# 2000 uses the coefficients fitted on 2008 to 2016, so it is an extrapolation back in time and cannot be validated
# An SSP group = 2050 and 2100 on the projection file with the tariff scenario of that SSP
years = [2050, 2100]
controls_hist = {1: controls_s1, 2: controls_s2}
controls_2000 = {1: controls_s1_2000, 2: controls_s2_2000}
tariffs = {1: tariffs_s1, 2: tariffs_s2}
fn_train_stage = {1: fn_train_s1, 2: fn_train_s2}
title_stage = {1: "Fe Extraction & Scrap to Production", 2: "Fe Production to In-use"}

runs = []
for stage in [1, 2]:
    if group == "hist":
        runs.append((stage, "2000", grid_hist, f"source_{stage}_rescaled", f"sink_{stage}", 2000, controls_2000[stage], fn_train_stage[stage], f"{title_stage[stage]}: 2000"))
        runs.append((stage, "2016", grid_hist, f"source_{stage}_rescaled", f"sink_{stage}", 2016, controls_hist[stage], fn_train_stage[stage], f"{title_stage[stage]}: 2016"))
    else:
        for year in years:
            runs.append((stage, f"{group}_{year}", proj_file, f"source_{stage}_{group}", f"sink_{stage}_{group}", year,
                         get_ssp_tariff_path(tariffs[stage], group, output_path), fn_train_stage[stage], f"{title_stage[stage]}: {group.upper()} {year}"))
print(len(runs), "runs")

# ---- 4. Run the model for every case, no plotting yet
fn_store = {}
for stage, name, grid_file, source_var, sink_var, year, tariff_path, fn_train, title in runs:

    # Build the flow network for this case
    fn = FlowNetwork(grid_file, source_var, sink_var, time=year)
    fn.country_ppml_results = fn_train.country_ppml_results
    fn.country_ppml_params  = fn_train.country_ppml_params

    # Gravity kernel, then balance to the source and sink totals, then drop flows below 10 t
    kernel = fn.build_grid_kernel_from_ppml(
        year=year,
        include_fixed_effects=False,
        country_to_grouped_region=json_path,
        distance_source='grid',
        trade_tariff_path=tariff_path,
        exporter_col='exp_ISO3',
        importer_col='imp_ISO3',
        tariff_col='tariff',
        verbose=True,
    )
    fn.balance_kernel_to_marginals(kernel=kernel, max_iters=500, tol=1e-6, verbose=True)
    fn.truncate_flow(min_flow=10, verbose=True)

    fn_store[(stage, name)] = fn

# ---- 5. Total flow of every case, saved per group. The hist file holds the 2016 totals that every other group needs for its ratio
totals = pd.DataFrame([{'stage': stage, 'name': name, 'total': float(np.nansum(fn_store[(stage, name)].flow))}
                       for stage, name, grid_file, source_var, sink_var, year, tariff_path, fn_train, title in runs])
totals.to_csv(output_path + f"flow_totals_{group}.csv", index=False)

# ---- 6. Mass displacement of every case, merge the two stages, aggregate to the region table
# Done before plotting, so a plotting error does not lose it
region_mapping = {
    'Australia and New Zealand': 'Oceania', 'Caribbean': 'Latin America and Caribbean',
    'Central America': 'Latin America and Caribbean', 'Central Asia': 'Rest of Asia',
    'Eastern Africa': 'Africa', 'Eastern Asia': 'Eastern Asia', 'Eastern Europe': 'Europe',
    'Melanesia': 'Oceania', 'Micronesia': 'Oceania', 'Middle Africa': 'Africa',
    'Northern Africa': 'Africa', 'Northern America': 'Northern America',
    'Northern Europe': 'Europe', 'Polynesia': 'Oceania', 'South America': 'Latin America and Caribbean',
    'South-eastern Asia': 'Rest of Asia', 'Southern Africa': 'Africa', 'Southern Asia': 'Rest of Asia',
    'Southern Europe': 'Europe', 'Western Africa': 'Africa', 'Western Asia': 'Rest of Asia'
}
lon_attr = {"units": "degrees_east", "modulo": 360., "point_spacing": "even", "axis": "X"}
lat_attr = {"units": "degrees_north", "point_spacing": "even", "axis": "Y"}
global_attr = {'Project': 'Surface Earth System Analysis and Modeling Environment (SESAME)',
               'Research Group': 'Integrated Earth System Dynamics',
               'Institution': 'McGill University',
               'Contact': 'eric.galbraith@mcgill.ca \nabdullah-al.faisal@mail.mcgill.ca',
               'Data Version': 'V2.0'}

case_names = [r[1] for r in runs if r[0] == 1]
regional_rows = []
for name in case_names:
    # 6.1 Mass displacement of each stage, saved per case
    fn_store[(1, name)].mass_displacement(
        output_dir=output_path, filename=f"gravity_mass_displacement_s1_{name}.nc")
    fn_store[(2, name)].mass_displacement(
        output_dir=output_path, filename=f"gravity_mass_displacement_s2_{name}.nc")

    ds_s1 = xr.open_dataset(output_path + f'gravity_mass_displacement_s1_{name}.nc')
    ds_s2 = xr.open_dataset(output_path + f'gravity_mass_displacement_s2_{name}.nc')

    ds_s1 = ds_s1.rename({'mass_displacement': 'mass_disp_ex2p'})
    ds_s1['mass_disp_ex2p'].attrs = {
        'long_name': 'Fe Extraction to Production Mass Displacement = sum(flow x distance) from each origin cell',
        'units': 'tonne-km'}
    ds_s2 = ds_s2.rename({'mass_displacement': 'mass_disp_p2ed'})
    ds_s2['mass_disp_p2ed'].attrs = {
        'long_name': 'Fe Production to End-use Mass Displacement = sum(flow x distance) from each origin cell',
        'units': 'tonne-km'}

    # 6.2 Global totals in Tt km (1 Tt km = 1e12 tonne-km)
    t1 = float(ds_s1['mass_disp_ex2p'].sum()) * 1e-12
    t2 = float(ds_s2['mass_disp_p2ed'].sum()) * 1e-12
    print(f"{name}: stage 1 {t1:.2f} Tt km, stage 2 {t2:.2f} Tt km, total {t1 + t2:.2f} Tt km")

    # 6.3 Merge the stages and save the grid file
    merged = xr.merge([ds_s1, ds_s2])
    merged['lon'].attrs = lon_attr
    merged['lat'].attrs = lat_attr
    merged.attrs = global_attr
    merged.to_netcdf(netcdf_path + f"Fe.mass_displacement.{name}.nc")

    # 6.4 Region table in Gt km (1e9 tonne-km), scenario and year from the case name
    df = ssm.grid_2_table(merged, resolution=1, aggregation="region_2", agg_function='SUM', verbose=False)
    for col in df.columns:
        if col != 'region_2':
            df[col] *= 1e-9
    df['Aggregate_Region'] = df['region_2'].map(region_mapping)
    df = df.groupby('Aggregate_Region').sum(numeric_only=True).reset_index()
    if name.startswith('ssp'):
        df['SSP'] = name.split('_')[0].upper()
        df['year'] = int(name.split('_')[1])
    else:
        df['SSP'] = 'Historical'
        df['year'] = int(name)
    regional_rows.append(df)

# ---- 6.5 Save the region table of this group, one file per group
regional_mass_displacement = pd.concat(regional_rows, ignore_index=True)
regional_mass_displacement.to_csv(output_path + f"regional_mass_displacement_{group}.csv", index=False)
print(regional_mass_displacement)

# ---- 7. Flow ratio to 2016 for each map (2016 = 1.0)
# The 2016 totals come from the hist group. An SSP group waits here until the hist run has saved them
while not os.path.exists(hist_totals_file):
    print("waiting for", hist_totals_file)
    time.sleep(60)
time.sleep(10)
hist_totals = pd.read_csv(hist_totals_file, dtype={'name': str}).set_index(['stage', 'name'])['total']

ratio = {}
for stage, name, grid_file, source_var, sink_var, year, tariff_path, fn_train, title in runs:
    ratio[(stage, name)] = float(totals.set_index(['stage', 'name']).loc[(stage, name), 'total']) / hist_totals.loc[(stage, "2016")]
    print(f"Stage {stage} {name}: ratio to 2016 = {ratio[(stage, name)]:.2f}")

# ---- 8. Plot the maps of this group
# Style = 2016 base style x flow ratio, alpha is capped at 1
for stage, name, grid_file, source_var, sink_var, year, tariff_path, fn_train, title in runs:

    # Circle bins as in the original maps, stage 1 starts at 1 and stage 2 at 0
    if stage == 1:
        bins = [1, 15, 30, 60, 100, np.inf]
    else:
        bins = [0, 15, 30, 60, 100, np.inf]

    r = ratio[(stage, name)]

    fn_store[(stage, name)].plot_network_map(
        title=title,
        radius=3,
        min_lw=BASE_MIN_LW * r, max_lw=BASE_MAX_LW * r, lw_scale='log',
        flow_alpha=True, min_alpha=min(BASE_MIN_ALPHA * r, 1.0), edge_alpha=min(BASE_EDGE_ALPHA * r, 1.0),
        color="orangered",
        bins=bins,
        labels=['<15', '15-30', '30-60', '60-100', '>100'],
        coverage=0.8, edge_cmap="inferno", steps=30,
        plot_style="bezier", curvature=0.25,
        output_dir=plot_path,
        filename=f"network_map_s{stage}_{name}_scaled.png",
    )
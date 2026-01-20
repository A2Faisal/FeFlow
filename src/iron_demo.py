# Import necessary libraries
import os
import numpy as np
import pandas as pd
import xarray as xr
from FlowNetwork import FlowNetwork
import sesame as ssm
from pathlib import Path

# Define directories
# raw_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'raw/')
# output_path = os.path.join(os.path.dirname(os.getcwd()),'data', 'output/')
# data_dir = os.path.join(os.path.dirname(os.getcwd()), 'data', 'netcdf/')
# demo_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'demo/')


ROOT = Path(__file__).resolve().parent
demo_dir = ROOT / "demo"
data_dir = demo_dir / "data"
output_path = data_dir / "output"
demo_path = ROOT / "demo"
demo_path.mkdir(parents=True, exist_ok=True)

print(data_dir)


print("Dasymetric Mapping: Gridding Iron Ore for 2021 and 2022")
print("--------------------------------------------------------------------------")

# Dasymetric Mapping or Iron Ore

# Load the data from the CSV file
df = pd.read_csv(data_dir + "iron_ore_merged.csv")
df['year'] = pd.to_datetime(df['year'])
df = df[(df['year'].dt.year >= 2021) & (df['year'].dt.year <= 2022)]
df['iron_ore'] = df['iron_ore'] * 1e6
df = df.dropna(subset=["iron_ore"])

# Dasymetric Mapping
ds_mine = xr.open_dataset(data_dir + "iron_mines.nc")

source = (
    "Disaggregated UNEP IRP Global Material Flows Database. (1970-2019).\n"
    "British Geological Survey. (1970-2022). World Mineral Statistics Dataset.\n"
    "USGS Iron Ore Statistics and Information (1998-2021).\n"
    "World Steel Association (1998-2021)."
)

years = list(sorted((df["year"].unique())))

dataset_list = []
for time in years:
    print(time)
    df_filtered = df[df["year"] == time].reset_index()
    ds = ssm.table_2_grid(surrogate_data=ds_mine, surrogate_variable="iron_ore_mines", tabular_column="iron_ore", 
                    tabular_data=df_filtered, variable_name="iron_ore", long_name="Iron Ore Extraction", units="g m-2 y-1", source=source,
                    time=time, normalize_by_area=True, verbose=True)
    dataset_list.append(ds)

merged_ds = xr.merge(dataset_list)
merged_ds.to_netcdf(output_path + "L.iron_ore.2021-2022.a.nc")
print(f"A netCDF file is saved to {output_path + "L.iron_ore.2021-2022.a.nc"}")
print(merged_ds)

print("--------------------------------------------------------------------------")

print("Generate Figure 2 of the Manuscript")
end_use_stocks = xr.open_dataset(data_dir + "T.iron_enduse.2000-2016.a.nc")
end_use_stocks = end_use_stocks[["stock_total"]]
# Calculate yearly flux (g m-2 y-1)
end_use_flux = end_use_stocks.diff(dim='time')  # Difference between years

# Align the time dimension (optional, to match the midpoints between years)
end_use_flux['time'] = end_use_stocks['time'].isel(time=slice(1, None))
# Assign the flux units
end_use_flux.attrs['units'] = 'g m-2 y-1'

iron_ore_extraction = xr.open_dataset(data_dir + "L.iron_ore.2000-2022.a.nc")
iron_ore_extraction = iron_ore_extraction.sel(time=slice('2000-01-01', '2016-01-01'))
crude_steel_production = xr.open_dataset(data_dir + "T.steel.2000-2022.a.nc")
crude_steel_production = crude_steel_production.sel(time=slice('2000-01-01', '2016-01-01'))

thres = 1
# Calculate the average flux over the entire time range for each component
extraction_flux = iron_ore_extraction['iron_metal'].mean(dim='time')  # Iron content flux
production_flux = crude_steel_production['crude_steel'].mean(dim='time')  # Crude steel production flux
# Assuming the average iron (Fe) content in steel globally is roughly 97%, with the remaining 2-3% consisting of carbon and other trace elements.
enduse_flux =(end_use_flux['stock_total'] * 0.97).mean(dim='time')
enduse_flux = enduse_flux.where(enduse_flux > thres, np.nan) 

# Calculate the net flow
net_flux = extraction_flux.fillna(0) - enduse_flux.fillna(0)
net_flux = net_flux.where(net_flux != 0, np.nan)

net_flux_ds = net_flux.to_dataset(name='net_flux')
# Assign units and attributes to the net flux for clarity
net_flux_ds.attrs['long_name'] = 'Net Iron Flow: (Extraction - End-Use)'
net_flux_ds.attrs['units'] = 'gFe m-2 y-1'

ssm.plot_map(dataset=net_flux_ds,
            variable="net_flux", 
            color="RdYlBu_r", 
            vmin=-100, 
            vmax=100,
            extend_min=True,
            extend_max=True, 
            title= 'Net Iron Flux: (Extraction - End-Use)', 
            label='gFe m-2 y-1', 
            levels=10,
            out_bound=False,
            remove_ata=True, 
            output_dir=output_path, 
            filename="Net_Fe_Flux_ex_2_end.pdf"
            )

print(f"A map is saved to {output_path + "Net_Fe_Flux_ex_2_end.pdf"}")

print("--------------------------------------------------------------------------")

print("Run the gravity model and generate the plots and demo map for stage 1 for 2016")
verbose = True

# Initialize the flow network with NetCDF data and variable names
grid_data_path = data_dir + 'L.T.iron_flows.2008-2016_adj.a.nc'
json_path = data_dir + 'grouped_region.json'
bilateral_csv_path = data_dir + 'iron_io_stage_1_adj.csv'
trade_tariff_path = data_dir + 'tariffsPairs_88_21_vbeta1-2024-12.csv'

year_list = list(range(2016, 2017, 1))

for year in year_list:
    fn = FlowNetwork(grid_data_path, 'source_1_adj', 'sink_1_adj', time=year)
    fn.gravity_model(distance='tariff', threshold_percentile=100, trade_tariff_path=trade_tariff_path, year=year, tariff_weight_factor=2, verbose=True)
    fn.ipf_flows(max_iters=100, tol=1e-6, verbose=verbose)
    fn.bilateral_flow(year, json_path)
    df, metrics_bilateral = fn.validate_bilateral(bilateral_csv_path, year=year, column='tonnes_adj_1', x_log=True, y_log=True, title="S1: Bilateral Fe Extraction to Production", x_label="Recorded Trade (log10)", y_label="Modelled Trade (log10)", fontsize=16, xmax=9, ymax=9, output_dir=output_path, filename=f"bilateral_trade_s1_{year}.pdf")
    metrics_regional = fn.regional_trade_comparison(x_log=True, y_log=True, title="Recorded vs Modelled Trade", x_label="Recorded Trade (log10)", y_label="Modelled Trade (log 10)", fontsize=16, xmax=9, ymax=9, rm_outliers=False, output_dir=output_path, filename=f"regional_trade_s1_{year}.pdf")
    fn.plot_network_map(title="S1: Fe Extraction to Production (Top 1500 Edges for Demo Run)", radius=3, color="darkblue", bins=[1, 15, 30, 60, 100, np.inf], labels=['0–15', '15–30', '30–60', '60–100', '>100'], num_edges=1500, edge_alpha=0.6, edge_cmap="magma", steps=20, output_dir=output_path, filename=f"network_map_s1_{year}.png")

print(f"A plot is saved to {output_path + "bilateral_trade_s1_2016.pdf"}")
print(f"A plot is saved to {output_path + "regional_trade_s1_2016.pdf"}")
print(f"A demo map is saved to {output_path + "network_map_s1_2016.png"}")

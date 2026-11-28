import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
from haversine import haversine
from pyproj import Geod
import json
import importlib.resources as pkg_resources
import os
import sesame as ssm
import networkx as nx

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import gme as gme


class FlowNetwork:
	def __init__(self, dataset, outflow_var, inflow_var, node_thresh=0, time=None, verbose=False):
		if isinstance(dataset, str):
			self.ds = xr.open_dataset(dataset)
		elif isinstance(dataset, xr.Dataset):
			self.ds = dataset
		else:
			raise TypeError("Expected a string path or an xarray.Dataset, but got {}".format(type(dataset)))
		if time:
			if isinstance(time, (int, np.integer)):
				time = str(time)
			self.ds = self.ds.sel(time=time).squeeze(drop=True)
		self.inflow_var = inflow_var
		self.outflow_var = outflow_var
		
		country_frac_path = pkg_resources.files(ssm).joinpath("data/country_fraction.1deg.2000-2023.a.nc")
		self.ds_country = xr.open_dataset(country_frac_path)

		try:
			assert(int(self.ds[self.outflow_var].sum().values) == int(self.ds[self.inflow_var].sum().values))
			self.total_flow = self.ds[self.outflow_var].sum().values
		except:
			if verbose:
				print(f"Warning: Total inflow ({self.ds[self.inflow_var].sum().values}) does not equal total outflow ({self.ds[self.outflow_var].sum().values})")
			self.total_flow = (self.ds[self.outflow_var].sum().values + self.ds[self.inflow_var].sum().values) / 2

		self.node_thresh = node_thresh
		self.selected_time = time

		# Extract valid coordinates
		df = (
			self.ds
			.reset_coords(drop=True)
			.stack(points=("lat", "lon"))
			.to_dataframe()
		)
		self.df = df.dropna(subset=[self.inflow_var, self.outflow_var], how='all')

		self.in_coords = df.index[(df[self.inflow_var].notna()) & (df[self.inflow_var] > node_thresh)].tolist()
		self.out_coords = df.index[(df[self.outflow_var].notna()) & (df[self.outflow_var] > node_thresh)].tolist()

		self.coord_to_in_idx = {coord: i for i, coord in enumerate(self.in_coords)}
		self.coord_to_out_idx = {coord: i for i, coord in enumerate(self.out_coords)}
		self.in_idx_to_coord = {i: coord for coord, i in self.coord_to_in_idx.items()}
		self.out_idx_to_coord = {i: coord for coord, i in self.coord_to_out_idx.items()}

		# Ensemble contains a notion of affinity between nodes
		self.ensemble = np.zeros((len(self.out_coords), len(self.in_coords)))

		# Flow contains an instantiation of flow between nodes based on the ensemble affinities
		self.flow = np.zeros_like(self.ensemble)

		# Predicted marginal df contains the predicted imports/exports distribution of the flows in and out of each country
		self.predicted_marginal_df = None

	def _gridded_inflow_outflow(self):
		# Get coords
		out_coords_array = np.array(self.out_coords)  # (O, 2) - lat, lon
		in_coords_array = np.array(self.in_coords)    # (I, 2)

		origin_lat, origin_lon = out_coords_array[:, 0], out_coords_array[:, 1]
		destination_lat, destination_lon = in_coords_array[:, 0], in_coords_array[:, 1]

		# Flow matrix
		flow_matrix = self.flow  # shape (O, I)

		# Total outflow per origin node (sum across destinations)
		outflow = flow_matrix.sum(axis=1)  # shape (origin,)

		# Total inflow per destination node (sum across origins)
		inflow = flow_matrix.sum(axis=0)   # shape (destination,)

		# Round lat/lon to 1-degree grid centers
		origin_lat_rounded = np.round(origin_lat, 1)
		origin_lon_rounded = np.round(origin_lon, 1)
		destination_lat_rounded = np.round(destination_lat, 1)
		destination_lon_rounded = np.round(destination_lon, 1)

		# Create grid for lat/lon
		lat_vals = np.arange(-89.5, 89.5, 1)
		lon_vals = np.arange(-179.5, 179.5, 1)

		# Initialize empty 2D arrays
		outflow_grid = np.full((len(lat_vals), len(lon_vals)), np.nan)
		inflow_grid = np.full((len(lat_vals), len(lon_vals)), np.nan)

		# Map outflow to grid
		for lat, lon, val in zip(origin_lat_rounded, origin_lon_rounded, outflow):
			lat_idx = np.where(lat_vals == lat)[0]
			lon_idx = np.where(lon_vals == lon)[0]
			if lat_idx.size > 0 and lon_idx.size > 0:
				outflow_grid[lat_idx[0], lon_idx[0]] = val

		# Map inflow to grid
		for lat, lon, val in zip(destination_lat_rounded, destination_lon_rounded, inflow):
			lat_idx = np.where(lat_vals == lat)[0]
			lon_idx = np.where(lon_vals == lon)[0]
			if lat_idx.size > 0 and lon_idx.size > 0:
				inflow_grid[lat_idx[0], lon_idx[0]] = val

		# Create xarray Dataset
		ds = xr.Dataset(
			data_vars={
				"flow": (["origin", "destination"], flow_matrix),
				"outflow": (["origin"], outflow),
				"inflow": (["destination"], inflow),
			},
			coords={
				"origin_lat": ("origin", origin_lat_rounded),
				"origin_lon": ("origin", origin_lon_rounded),
				"destination_lat": ("destination", destination_lat_rounded),
				"destination_lon": ("destination", destination_lon_rounded),
			},
			attrs={
				"description": "Gravity model flow matrix with inflow/outflow totals",
				"flow_units": self.ds[self.inflow_var].attrs.get("units", "tonne per grid"),
			}
		)
		self.ds_flow = ds
		return ds

	def save_to_netcdf(self, output_dir=None, filename=None):
		ds = self._gridded_inflow_outflow()
		# Determine directory: user-provided or script directory
		save_dir = output_dir or os.path.dirname(os.path.abspath(__file__))
		# Determine filename: use provided or default
		filename = filename or "gravity_model_output.nc"
		# Full path
		save_path = os.path.join(save_dir, filename)
		# Save dataset
		ds.to_netcdf(save_path)
		print(f"NetCDF file saved to: {save_path}")

	def mass_displacement(self, output_dir=None, filename=None):
		ds_flow = self._gridded_inflow_outflow()
		flow = ds_flow["flow"].values
		origin_lat = ds_flow["origin_lat"].values
		origin_lon = ds_flow["origin_lon"].values
		destination_lat = ds_flow["destination_lat"].values
		destination_lon = ds_flow["destination_lon"].values

		# Create 1D sorted unique lat/lon values assuming 1-degree regular grid
		lats = np.arange(-89.5, 90, 1)   # 180 rows
		lons = np.arange(-179.5, 180, 1) # 360 columns

		# Build lat-lon to index mapping
		lat_to_idx = {lat: i for i, lat in enumerate(lats)}
		lon_to_idx = {lon: i for i, lon in enumerate(lons)}

		# Initialize output array (lat x lon)
		mass_disp_grid = np.full((len(lats), len(lons)), np.nan)

		# Precompute distance matrix
		n_origin = len(origin_lat)
		n_dest = len(destination_lat)

		distance_matrix = np.zeros((n_origin, n_dest))
		for i in range(n_origin):
			coord_i = (origin_lat[i], origin_lon[i])
			for j in range(n_dest):
				coord_j = (destination_lat[j], destination_lon[j])
				distance_matrix[i, j] = haversine(coord_i, coord_j)  # in km

		# A cell that is both the origin and destination of a flow (self-loop,
		# same grid cell) gets haversine distance exactly 0. Left as 0, any
		# locally-retained flow (flow[i,i] > 0 -- now possible since
		# build_grid_kernel_from_ppml no longer forces self-loop kernel
		# weight to 0) would silently contribute zero to mass displacement
		# instead of a real, small, nonzero distance, undercounting the
		# total. Mirror the kernel's own self_distance="geometric" treatment
		# here so the two stay consistent: substitute each self-loop cell's
		# own internal distance (mean distance within a region of its own
		# area) instead of 0.
		self_loop_mask = distance_matrix <= 0
		if np.any(self_loop_mask):
			internal_dist = self._cell_internal_distance(origin_lat, dlat=1.0, dlon=1.0)
			distance_matrix = np.where(self_loop_mask, internal_dist[:, None], distance_matrix)

		# Calculate mass displacement for each origin cell
		mass_displacement = np.nansum(flow * distance_matrix, axis=1)

		# Fill the 2D grid
		for i in range(n_origin):
			lat = origin_lat[i]
			lon = origin_lon[i]
			row = lat_to_idx.get(lat)
			col = lon_to_idx.get(lon)
			if row is not None and col is not None:
				mass_disp_grid[row, col] = mass_displacement[i]

		# Create xarray.Dataset with 2D lat-lon coordinates
		ds_mass_disp = xr.Dataset(
			{
				"mass_displacement": (("lat", "lon"), mass_disp_grid)
			},
			coords={
				"lat": lats,
				"lon": lons
			},
			attrs={
				"units": "tonne-km",
				"description": "Mass displacement = sum(flow × distance) from each origin cell"
			}
		)
		
		if output_dir is None and filename is None:
			print("No output directory or filename provided. Returning xarray.Dataset without saving.")
			self.ds_mass_disp = ds_mass_disp
			return ds_mass_disp
		else:
			save_path = os.path.join(output_dir, filename)
			# Save dataset
			ds_mass_disp.to_netcdf(save_path)
			self.ds_mass_disp = ds_mass_disp
			return ds_mass_disp

	@classmethod
	def load_data(cls, input_path, verbose=False):
		"""
		Load a FlowNetwork from a compressed file.
		
		Parameters:
			input_path (str): Path to the compressed file
			verbose (bool): Whether to print progress information
			
		Returns:
			FlowNetwork: A new FlowNetwork instance with the loaded data
		"""
		import os
		import shutil
		import tempfile
		
		if verbose:
			print(f"Loading FlowNetwork data from {input_path}...")
			
		# Create temporary directory
		with tempfile.TemporaryDirectory() as temp_dir:
			# Extract zip file
			shutil.unpack_archive(input_path, temp_dir, 'zip')
			
			# Load dataset
			ds = xr.load_dataset(os.path.join(temp_dir, 'dataset.nc'))
			
			# Load metadata
			metadata = np.load(os.path.join(temp_dir, 'metadata.npy'), allow_pickle=True).item()
			
			# Create FlowNetwork instance
			flow_network = cls(
				dataset=ds,
				outflow_var=metadata['outflow_var'],
				inflow_var=metadata['inflow_var'],
				node_thresh=metadata['node_thresh'],
				time=metadata['selected_time'],
				verbose=verbose
			)
			
			# Load numpy arrays
			flow_network.ensemble = np.load(os.path.join(temp_dir, 'ensemble.npy'))
			flow_network.flow = np.load(os.path.join(temp_dir, 'flow.npy'))
			
			# Load predicted marginal dataframe if it exists
			predicted_marginal_path = os.path.join(temp_dir, 'predicted_marginal.csv')
			if os.path.exists(predicted_marginal_path):
				flow_network.predicted_marginal_df = pd.read_csv(predicted_marginal_path)
			
		if verbose:
			print("✓ Data loaded successfully")

		return flow_network

	@classmethod
	def from_raw_marginals(cls, ds_flow_raw, source_var, sink_var, out_var=None,
							node_thresh=0, time=None, out_path=None, verbose=True):
		"""
		Rescale a raw source field to match its paired sink field's total mass
		per time step, then construct a FlowNetwork directly from the result.

		source_1/sink_1/source_2/sink_2 in the raw NetCDF come from independent
		data sources and are not expected to balance exactly, unlike
		source_X_adj/sink_X_adj (which were built to match the Z-matrix
		bilateral totals). FlowNetwork requires source.sum() == sink.sum() for
		a given time slice, so source_var is uniformly rescaled (multiplicatively,
		preserving its spatial pattern) to sink_var's total; sink_var is left
		untouched.

		Parameters
		----------
		ds_flow_raw : xr.Dataset or str
			The raw NetCDF (e.g. L.T.iron_flows.2000-2016.raw_v4.a.nc).
		source_var, sink_var : str
			Names of the paired source/sink variables in ds_flow_raw.
		out_var : str or None
			Name for the rescaled source variable. Defaults to f"{source_var}_rescaled".
		node_thresh, time : passed through to FlowNetwork.__init__.
		out_path : str or None
			If given, writes the rescaled dataset to this path before constructing
			the FlowNetwork.
		verbose : bool

		Returns
		-------
		FlowNetwork
		"""
		out_var = out_var or f"{source_var}_rescaled"
		ds_out = cls._rescale_raw_marginals(
			ds_flow_raw, [(source_var, sink_var, out_var)],
			out_path=out_path, verbose=verbose,
		)
		return cls(ds_out, outflow_var=out_var, inflow_var=sink_var,
				   node_thresh=node_thresh, time=time, verbose=verbose)

	@staticmethod
	def rescale_raw_marginals(ds_flow_raw, source_sink_pairs, out_path=None, verbose=True):
		"""
		Rescale each raw source field to match its paired sink field's total
		mass, per time step, on the RAW (non-bilateral-adjusted) satellite grid.

		source_sink_pairs : list of (source_var, sink_var, out_source_var)
			e.g. [('source_1', 'sink_1', 'source_1_rescaled'),
				  ('source_2', 'sink_2', 'source_2_rescaled')]
			Only source_var is rescaled; sink_var is copied through unchanged.

		Returns
		-------
		xr.Dataset
		"""
		if isinstance(ds_flow_raw, str):
			ds_flow_raw = xr.open_dataset(ds_flow_raw)

		ds_out = ds_flow_raw.copy()

		for source_var, sink_var, out_var in source_sink_pairs:
			src = ds_flow_raw[source_var]
			snk = ds_flow_raw[sink_var]

			non_time_dims = [d for d in src.dims if d != "time"]
			src_total = src.sum(dim=non_time_dims)
			snk_total = snk.sum(dim=non_time_dims)

			safe_src_total = src_total.where(src_total > 0, 1.0)
			scale = xr.where(src_total > 0, snk_total / safe_src_total, 1.0)

			ds_out[out_var] = src * scale
			ds_out[out_var].attrs = dict(src.attrs)
			ds_out[out_var].attrs["note"] = f"rescaled to match {sink_var} totals per time step"

			if verbose:
				print(f"\n=== Rescaling {source_var} -> {out_var} (target: {sink_var}) ===")
				for t in ds_flow_raw["time"].values:
					s0 = float(src.sel(time=t).sum())
					s1 = float(snk.sel(time=t).sum())
					s2 = float(ds_out[out_var].sel(time=t).sum())
					print(f"  {t}: raw={s0*1e-9:.3f} Gt  target={s1*1e-9:.3f} Gt  "
						  f"rescaled={s2*1e-9:.3f} Gt  factor={float(scale.sel(time=t)):.4f}")

		if out_path:
			ds_out.to_netcdf(out_path)
			if verbose:
				print(f"\nSaved: {out_path}")

		return ds_out

	## Helper Functions ##
	def _label_all_nodes(self, year):
		if year > 2023:
			ts = np.datetime64(f"{2023}-01-01")
			ds_slice = self.ds_country.sel(time=ts)
		else: 
			ts = np.datetime64(f"{year}-01-01")
			ds_slice = self.ds_country.sel(time=ts)
		da_iso3 = ds_slice.to_array(dim="ISO3")

		def _pick(lat, lon):
			return da_iso3.sel(lat=lat, lon=lon, method="nearest").idxmax(dim="ISO3").item()

		# Label nodes based on coordinates (efficient, direct)
		self.out_iso3_dict = {coord: _pick(*coord) for coord in self.out_coords}
		self.in_iso3_dict = {coord: _pick(*coord) for coord in self.in_coords}

	def _coord_to_index(self, coord, kind='in'):
		if kind == 'in':
			return self.coord_to_in_idx[coord]
		elif kind == 'out':
			return self.coord_to_out_idx[coord]

	def _index_to_coord(self, idx, kind='in'):
		if kind == 'in':
			return self.in_idx_to_coord[idx]
		elif kind == 'out':
			return self.out_idx_to_coord[idx]
				
	def _pairwise_haversine(self, in_coords, out_coords):
		"""
		Compute the pairwise haversine distances between all in_coords and out_coords.

		Parameters:
			in_coords (np.ndarray): Shape (M, 2) for M inflow coordinates
			out_coords (np.ndarray): Shape (N, 2) for N outflow coordinates

		Returns:
			distances (np.ndarray): Shape (M, N) where dist[i, j] is distance from in_coords[i] to out_coords[j]
		"""
		lat1 = np.radians(in_coords[:, 0])[:, np.newaxis]  # shape (I, 1)
		lon1 = np.radians(in_coords[:, 1])[:, np.newaxis]
		lat2 = np.radians(out_coords[:, 0])[np.newaxis, :]  # shape (1, O)
		lon2 = np.radians(out_coords[:, 1])[np.newaxis, :]

		dlat = np.abs(lat2 - lat1)  # shape (I, O)
		dlon = np.abs(lon2 - lon1)
		dlon = np.where(dlon > np.pi, dlon - 2 * np.pi, dlon)  # Correct for wraparound in longitude
    
		a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
		c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

		return 6371 * c  # Earth's radius in km

	def _grid_cell_area_km2(self, lat_deg, dlat=1.0, dlon=1.0, radius_km=6371):
		"""
		Area (km^2) of a lat/lon grid cell spanning dlat x dlon degrees, centered
		at lat_deg. Exact spherical-cap formula (area = R^2 * dlon_rad *
		(sin(lat2) - sin(lat1))), so it correctly shrinks toward the poles even
		though grid spacing is a constant number of degrees. Validated against
		this project's own 'grid_area' netCDF variable (agrees within ~0.4%).
		"""
		lat_deg = np.asarray(lat_deg, dtype=float)
		lat1 = np.radians(lat_deg - dlat / 2.0)
		lat2 = np.radians(lat_deg + dlat / 2.0)
		dlon_rad = np.radians(dlon)
		return (radius_km ** 2) * dlon_rad * (np.sin(lat2) - np.sin(lat1))

	def _cell_internal_distance(self, lat_deg, dlat=1.0, dlon=1.0, factor=0.67, radius_km=6371):
		"""
		Geometric "mean distance within this region" estimate for a single grid
		cell, used only for a self-loop (a cell that is simultaneously a source
		and a sink, where the true haversine distance is exactly 0). Same
		formula CEPII uses for a country's own/internal distance (Head, Mayer &
		Ries 2010: dist_intra = factor * sqrt(area / pi), i.e. `factor` times
		the radius of a disk with the same area as the region) -- applied here
		to the grid cell's own real area instead of a country's, since no
		control file has a literal "distance" entry for a single grid cell.
		"""
		area_km2 = self._grid_cell_area_km2(lat_deg, dlat=dlat, dlon=dlon, radius_km=radius_km)
		return factor * np.sqrt(area_km2 / np.pi)

	def _compute_country_centroids(self, year):
		import numpy as np
		ts = np.datetime64(f"{year}-01-01")
		ds_slice = self.ds_country.sel(time=ts)
		centroids = {}
		for iso3 in ds_slice.data_vars:
			da = ds_slice[iso3]
			total_weight = da.sum()
			if total_weight > 0:
				lat_cent = (da * da.lat).sum() / total_weight
				lon_cent = (da * da.lon).sum() / total_weight
				centroids[iso3] = (lat_cent.values, lon_cent.values)
			else:
				centroids[iso3] = (np.nan, np.nan)
		self.country_centroids = centroids

	def _compute_flow_weighted_centroids(self, country_to_grouped_region=None, label_year=None, verbose=False):
		"""
		Centroids weighted by this FlowNetwork's own gridded mass
		(self.outflow_var for exporters, self.inflow_var for importers)
		instead of land area. Where the Z-matrix commodity is produced or
		consumed (e.g. a mining region) is often nowhere near a country's
		geographic or population centre, so land-area/CEPII-style centroids
		can misrepresent the effective distance for this specific flow.

		self.df/out_coords/in_coords reflect a single snapshot year fixed
		at FlowNetwork construction time, so these centroids are computed
		once from that snapshot rather than per training-year — same
		convention as out_coords/in_coords themselves.

		If country_to_grouped_region (ISO3 -> group label dict) is given,
		grouped/RoW labels are resolved as the mass-weighted average of
		their member countries' centroids, so lookups for e.g. "RoW3"
		succeed instead of silently returning NaN.
		"""
		label_year = label_year or int(str(self.selected_time)[:4])
		self._label_all_nodes(label_year)

		out_lat = np.array([c[0] for c in self.out_coords])
		out_lon = np.array([c[1] for c in self.out_coords])
		out_val = self.df.loc[self.out_coords][self.outflow_var].values.astype(float)
		out_iso = np.array([self.out_iso3_dict[c] for c in self.out_coords])

		in_lat = np.array([c[0] for c in self.in_coords])
		in_lon = np.array([c[1] for c in self.in_coords])
		in_val = self.df.loc[self.in_coords][self.inflow_var].values.astype(float)
		in_iso = np.array([self.in_iso3_dict[c] for c in self.in_coords])

		def _weighted_centroids(lat, lon, val, iso):
			centroids, mass = {}, {}
			for code in np.unique(iso):
				mask = iso == code
				w = val[mask]
				total = w.sum()
				mass[code] = total
				if total > 0:
					centroids[code] = (np.average(lat[mask], weights=w), np.average(lon[mask], weights=w))
				else:
					centroids[code] = (np.nan, np.nan)
			return centroids, mass

		exp_centroids, exp_mass = _weighted_centroids(out_lat, out_lon, out_val, out_iso)
		imp_centroids, imp_mass = _weighted_centroids(in_lat, in_lon, in_val, in_iso)

		if country_to_grouped_region:
			grouped_to_members = {}
			for iso3, grp in country_to_grouped_region.items():
				grouped_to_members.setdefault(grp, []).append(iso3)

			def _grouped_centroid(centroids, mass_by_iso):
				grouped = {}
				for grp, members in grouped_to_members.items():
					lat_w = lon_w = w_sum = 0.0
					for m in members:
						c = centroids.get(m)
						w = mass_by_iso.get(m, 0.0)
						if c is None or not np.isfinite(c[0]) or w <= 0:
							continue
						lat_w += c[0] * w
						lon_w += c[1] * w
						w_sum += w
					if w_sum > 0:
						grouped[grp] = (lat_w / w_sum, lon_w / w_sum)
				return grouped

			exp_centroids.update(_grouped_centroid(exp_centroids, exp_mass))
			imp_centroids.update(_grouped_centroid(imp_centroids, imp_mass))

		self.exp_flow_centroids = exp_centroids
		self.imp_flow_centroids = imp_centroids

		if verbose:
			n_exp_zero = sum(1 for v in exp_centroids.values() if not np.isfinite(v[0]))
			n_imp_zero = sum(1 for v in imp_centroids.values() if not np.isfinite(v[0]))
			print(f"Flow-weighted centroids: {len(exp_centroids)} exporter labels "
				  f"({n_exp_zero} zero-mass), {len(imp_centroids)} importer labels ({n_imp_zero} zero-mass).")

		return exp_centroids, imp_centroids

	def _distance_tariff(self, trade_tariff_path, year, tariff_weight_factor=1.0,
						mode='exponential', alpha=1.0, a=2.0, b=10, c=0.3, verbose=False):
		self._label_all_nodes(year)

		tariff_df = pd.read_csv(trade_tariff_path)
		tariff_df_year = tariff_df[tariff_df["year"] == year].copy()
		max_tariff = tariff_df_year["tariff"].max()
		tariff_df_year["normalized_tariff"] = tariff_df_year["tariff"] / max_tariff
		tariff_dict = tariff_df_year.set_index(["iso2", "iso1"])["normalized_tariff"].to_dict()

		in_coords_array = np.array(self.in_coords)
		out_coords_array = np.array(self.out_coords)
		distances = self._pairwise_haversine(out_coords_array, in_coords_array)
		distances[distances == 0] = np.nan

		tariff_matrix = np.zeros_like(distances)
		for i, out_coord in enumerate(self.out_coords):
			exporter = self.out_iso3_dict[out_coord]
			for j, in_coord in enumerate(self.in_coords):
				importer = self.in_iso3_dict[in_coord]
				normalized_tariff = tariff_dict.get((exporter, importer), 1.0)
				tariff_matrix[i, j] = normalized_tariff

		if mode == 'linear':
			adjusted_distances = distances * (1 + tariff_weight_factor * tariff_matrix)
		elif mode == 'power':
			adjusted_distances = distances * (1 + tariff_matrix) ** alpha
			print('done!')
		elif mode == 'sigmoid':
			scale = 1 + a / (1 + np.exp(-b * (tariff_matrix - c)))
			adjusted_distances = distances * scale
		elif mode == 'piecewise':
			penalty = np.where(tariff_matrix < 0.1, 1.0,
					np.where(tariff_matrix < 0.3, 1.2, 1.6))
			adjusted_distances = distances * penalty
		else:  # default: exponential
			adjusted_distances = distances * np.exp(tariff_weight_factor * tariff_matrix)

		if verbose:
			print(f"[{mode.upper()}] Mean adjusted distance: {np.nanmean(adjusted_distances):.2f}")

		return adjusted_distances

	def _scatterplot(
		self,
		df,
		x_col,
		y_col,
		x_log=False,
		y_log=False,
		title="Recorded vs Modelled Trade",
		x_label="Recorded Trade",
		y_label="Modelled Trade",
		fontsize=12,
		xmax=None,
		ymax=None,
		rm_outliers=False,
		ax=None,
		scatter_color="#1f4e79",
		point_size=18,
		point_alpha=0.55,
		show_factor_bands=True,
		factor_bands=(2, 5),
		show_fit_line=False,
		annotate=True,
		panel_label=None,
	):
		"""
		Publication-style scatter plot for bilateral flow validation.

		Key features:
		- 1-to-1 line
		- factor-of-2 and factor-of-5 error bands
		- log10-space validation metrics when x_log=True and y_log=True
		- clean figure aesthetics suitable for manuscript figures

		Notes:
		- MALE = mean absolute log10 error
		- MedALE = median absolute log10 error
		- typical_error_factor = 10 ** MALE
		"""

		import numpy as np
		import matplotlib.pyplot as plt

		# -----------------------------
		# Basic cleaning
		# -----------------------------
		required_cols = [x_col, y_col]
		if "ISO3" in df.columns:
			required_cols.append("ISO3")

		df_copy = df.dropna(subset=required_cols).copy()

		if x_log:
			df_copy = df_copy[df_copy[x_col] > 0].copy()
			df_copy["x_plot"] = np.log10(df_copy[x_col])
		else:
			df_copy["x_plot"] = df_copy[x_col]

		if y_log:
			df_copy = df_copy[df_copy[y_col] > 0].copy()
			df_copy["y_plot"] = np.log10(df_copy[y_col])
		else:
			df_copy["y_plot"] = df_copy[y_col]

		# -----------------------------
		# Optional outlier removal
		# -----------------------------
		if rm_outliers and len(df_copy) > 0:
			Q1_x, Q3_x = df_copy["x_plot"].quantile([0.25, 0.75])
			Q1_y, Q3_y = df_copy["y_plot"].quantile([0.25, 0.75])

			IQR_x = Q3_x - Q1_x
			IQR_y = Q3_y - Q1_y

			df_copy = df_copy[
				(df_copy["x_plot"] >= Q1_x - 1.5 * IQR_x)
				& (df_copy["x_plot"] <= Q3_x + 1.5 * IQR_x)
				& (df_copy["y_plot"] >= Q1_y - 1.5 * IQR_y)
				& (df_copy["y_plot"] <= Q3_y + 1.5 * IQR_y)
			].copy()

		x_vals = df_copy["x_plot"].to_numpy()
		y_vals = df_copy["y_plot"].to_numpy()

		# -----------------------------
		# Default stats
		# -----------------------------
		stats = {
			"R2": np.nan,
			"RMSLE": np.nan,
			"MALE": np.nan,
			"MedALE": np.nan,
			"RMSE": np.nan,
			"MAE": np.nan,
			"MeanError": np.nan,
			"BiasLog10": np.nan,
			"within_2x": np.nan,
			"within_5x": np.nan,
			"within_10x": np.nan,
			"typical_error_factor": np.nan,
			"n_points": len(df_copy),
		}

		# -----------------------------
		# Compute validation statistics
		# -----------------------------
		if len(df_copy) > 1:
			corr = np.corrcoef(x_vals, y_vals)[0, 1]
			r2 = corr**2 if np.isfinite(corr) else np.nan
			stats["R2"] = r2

			if x_log and y_log:
				log_error = y_vals - x_vals
				abs_log_error = np.abs(log_error)

				rmsle = np.sqrt(np.mean(log_error**2))
				male = np.mean(abs_log_error)
				medale = np.median(abs_log_error)
				bias_log10 = np.mean(log_error)

				stats["RMSLE"] = rmsle
				stats["MALE"] = male
				stats["MedALE"] = medale
				stats["BiasLog10"] = bias_log10
				stats["within_2x"] = np.mean(abs_log_error <= np.log10(2))
				stats["within_5x"] = np.mean(abs_log_error <= np.log10(5))
				stats["within_10x"] = np.mean(abs_log_error <= 1.0)
				stats["typical_error_factor"] = 10**male

				metrics_text = (
					f"$R^2$ = {r2:.2f}\n"
					f"RMSLE = {rmsle:.2f}\n"
					f"MALE = {male:.2f}\n"
					f"Within 2× = {100 * stats['within_2x']:.0f}%\n"
					f"Within 5× = {100 * stats['within_5x']:.0f}%\n"
					f"$n$ = {len(df_copy)}"
				)

			else:
				error = y_vals - x_vals
				abs_error = np.abs(error)

				rmse = np.sqrt(np.mean(error**2))
				mae = np.mean(abs_error)
				mean_error = np.mean(error)

				stats["RMSE"] = rmse
				stats["MAE"] = mae
				stats["MeanError"] = mean_error

				metrics_text = (
					f"$R^2$ = {r2:.2f}\n"
					f"RMSE = {rmse:.3g}\n"
					f"MAE = {mae:.3g}\n"
					f"Mean error = {mean_error:.3g}\n"
					f"$n$ = {len(df_copy)}"
				)
		else:
			metrics_text = "Not enough points"

		# -----------------------------
		# Figure setup
		# -----------------------------
		if ax is None:
			fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=300)
		else:
			fig = ax.figure

		# Use clean manuscript-style settings
		ax.set_facecolor("white")

		# -----------------------------
		# Scatter points
		# -----------------------------
		ax.scatter(
			x_vals,
			y_vals,
			s=point_size,
			alpha=point_alpha,
			color=scatter_color,
			edgecolors="none",
			rasterized=True,
			zorder=3,
		)

		# -----------------------------
		# Axis limits and 1-to-1 line
		# -----------------------------
		if len(x_vals) > 0:
			min_val = np.nanmin([np.nanmin(x_vals), np.nanmin(y_vals)])
			max_val = np.nanmax([np.nanmax(x_vals), np.nanmax(y_vals)])
		else:
			min_val, max_val = 0, 1

		if xmax is not None:
			max_val = max(max_val, xmax)
		if ymax is not None:
			max_val = max(max_val, ymax)

		data_range = max_val - min_val
		pad = 0.04 * data_range if data_range > 0 else 1.0

		plot_min = min_val - pad
		plot_max = max_val + pad

		x_line = np.linspace(plot_min, plot_max, 300)

		ax.plot(
			x_line,
			x_line,
			color="black",
			linestyle="-",
			linewidth=1.4,
			label="1:1",
			zorder=2,
		)

		# -----------------------------
		# Factor error bands
		# -----------------------------
		if show_factor_bands:
			band_styles = {
				2: {"color": "#d95f02", "linestyle": "--", "linewidth": 1.1},
				5: {"color": "#7570b3", "linestyle": ":", "linewidth": 1.3},
				10: {"color": "#999999", "linestyle": "-.", "linewidth": 1.0},
			}

			for factor in factor_bands:
				style = band_styles.get(
					factor,
					{"color": "#666666", "linestyle": ":", "linewidth": 1.1},
				)

				if x_log and y_log:
					offset = np.log10(factor)

					ax.plot(
						x_line,
						x_line + offset,
						label=f"±{factor}×",
						zorder=1,
						**style,
					)
					ax.plot(
						x_line,
						x_line - offset,
						zorder=1,
						**style,
					)

				elif (not x_log) and (not y_log):
					ax.plot(
						x_line,
						factor * x_line,
						label=f"±{factor}×",
						zorder=1,
						**style,
					)
					ax.plot(
						x_line,
						x_line / factor,
						zorder=1,
						**style,
					)

		# -----------------------------
		# Optional fitted regression line
		# -----------------------------
		if show_fit_line and len(df_copy) > 1:
			slope, intercept = np.polyfit(x_vals, y_vals, 1)
			ax.plot(
				x_line,
				slope * x_line + intercept,
				color="#4d4d4d",
				linestyle="-.",
				linewidth=1.2,
				label=f"Fit: {slope:.2f}x + {intercept:.2f}",
				zorder=2,
			)

		# -----------------------------
		# Annotation box
		# -----------------------------
		if annotate:
			ax.text(
				0.055,
				0.945,
				metrics_text,
				transform=ax.transAxes,
				fontsize=fontsize - 1,
				va="top",
				ha="left",
				linespacing=1.25,
				bbox=dict(
					facecolor="white",
					edgecolor="#333333",
					linewidth=0.8,
					boxstyle="round,pad=0.35",
					alpha=0.92,
				),
				zorder=10,
			)

		# -----------------------------
		# Optional panel label
		# -----------------------------
		if panel_label is not None:
			ax.text(
				-0.12,
				1.04,
				panel_label,
				transform=ax.transAxes,
				fontsize=fontsize + 2,
				fontweight="bold",
				va="bottom",
				ha="left",
			)

		# -----------------------------
		# Labels and style
		# -----------------------------
		ax.set_title(title, fontsize=fontsize + 1, pad=8)
		ax.set_xlabel(x_label, fontsize=fontsize)
		ax.set_ylabel(y_label, fontsize=fontsize)

		ax.set_xlim(plot_min, plot_max)
		ax.set_ylim(plot_min, plot_max)

		if xmax is not None:
			ax.set_xlim(right=xmax)
		if ymax is not None:
			ax.set_ylim(top=ymax)

		ax.set_aspect("equal", adjustable="box")

		ax.tick_params(
			axis="both",
			which="major",
			labelsize=fontsize - 1,
			direction="out",
			length=4,
			width=0.8,
			color="black",
		)

		ax.tick_params(
			axis="both",
			which="minor",
			direction="out",
			length=2,
			width=0.6,
			color="black",
		)

		for spine in ["top", "right"]:
			ax.spines[spine].set_visible(False)

		for spine in ["left", "bottom"]:
			ax.spines[spine].set_linewidth(0.9)
			ax.spines[spine].set_color("black")

		ax.grid(False)

		legend = ax.legend(
			loc="lower right",
			frameon=False,
			fontsize=fontsize - 2,
			handlelength=2.2,
			borderaxespad=0.6,
		)

		if legend is not None:
			for handle in legend.legend_handles:
				try:
					handle.set_alpha(1.0)
				except Exception:
					pass

		plt.tight_layout()

		return stats, fig

	def _bezier_arc(self, lon1, lat1, lon2, lat2,
					curvature=0.25,
					npts=20):
		"""
		Quadratic Bezier curve in lon-lat space.
		"""

		dx = lon2 - lon1
		dy = lat2 - lat1

		dist = np.hypot(dx, dy)

		mx = (lon1 + lon2) / 2
		my = (lat1 + lat2) / 2

		nx = -dy
		ny = dx

		norm = np.hypot(nx, ny)

		if norm > 0:
			nx /= norm
			ny /= norm

		bend = curvature * dist

		cx = mx + bend * nx
		cy = my + bend * ny

		t = np.linspace(0, 1, npts)

		x = (
			(1 - t) ** 2 * lon1
			+ 2 * (1 - t) * t * cx
			+ t ** 2 * lon2
		)

		y = (
			(1 - t) ** 2 * lat1
			+ 2 * (1 - t) * t * cy
			+ t ** 2 * lat2
		)

		return np.column_stack([x, y])
	
	## New modification

	def prepare_country_gravity_data(
		self,
		bilateral_csv_path,
		year,
		flow_col="tonnes",
		controls_csv_path=None,
		controls_merge_cols=("exp_ISO3", "imp_ISO3", "year"),
		trade_tariff_path=None,
		exporter_col='iso2',
		importer_col='iso1',
		tariff_file_col='tariff',
		compute_distance_from_centroids=False,
		centroid_source='flow',   # "flow" (mass-weighted from this grid) or "land_area"
		country_to_grouped_region=None,   # dict, or path to grouped_region.json; needed to resolve RoW labels
		drop_domestic=True,
		distance_col="dist_km_geo",   # which column of controls_csv_path to use as dist_km: "dist_km_cepii", "dist_km_gdp", "dist_km_geo" (default -- matches build_grid_kernel_from_ppml's real-geography distance), or "dist_km" for an older single-column controls file
		min_positive_distance=1e-6,
		aggregation_level="all",   # "all" or "iso3"
		verbose=False,
	):

		if aggregation_level not in ["all", "iso3"]:
			raise ValueError("aggregation_level must be 'all' or 'iso3'")

		# trade_df = pd.read_csv(bilateral_csv_path).copy()
		# trade_df = trade_df[trade_df["year"] == year].copy()

		# required_cols = {"exp_ISO3", "imp_ISO3", "year", flow_col}
		# missing = required_cols - set(trade_df.columns)
		# if missing:
		# 	raise ValueError(f"Missing required trade columns: {missing}")

		# trade_df = trade_df.rename(columns={flow_col: "flow"})

		# if aggregation_level == "iso3":
		# 	mask = (
		# 		trade_df["exp_ISO3"].astype(str).str.contains("RoW", na=False) |
		# 		trade_df["imp_ISO3"].astype(str).str.contains("RoW", na=False)
		# 	)
		# 	trade_df = trade_df[~mask].copy()

		# if drop_domestic:
		# 	trade_df = trade_df[trade_df["exp_ISO3"] != trade_df["imp_ISO3"]].copy()

		# # --- Merge Bilateral Controls ---
		# if controls_csv_path is not None:
		# 	controls_df = pd.read_csv(controls_csv_path).copy()
		# 	merge_cols = list(controls_merge_cols)
		# 	missing_controls = set(merge_cols) - set(controls_df.columns)
		# 	if missing_controls:
		# 		raise ValueError(f"Missing merge columns in controls CSV: {missing_controls}")
		# 	trade_df = trade_df.merge(controls_df, on=merge_cols, how="left")

		# ── N×N zero-inclusive panel (SST 2006) ──────────────────────────────
		if controls_csv_path is not None:
			controls_df = pd.read_csv(controls_csv_path).copy()
			merge_cols_list = list(controls_merge_cols)
			controls_df = controls_df[controls_df["year"] == year].copy()

			flow_df = pd.read_csv(bilateral_csv_path).copy()
			flow_df = flow_df[flow_df["year"] == year].copy()
			flow_df = flow_df.rename(columns={flow_col: "flow"})

			# Controls is the backbone → zeros fill unobserved pairs
			trade_df = controls_df.merge(
				flow_df[["exp_ISO3", "imp_ISO3", "year", "flow"]],
				on=merge_cols_list,
				how="left",
			)
			trade_df["flow"] = trade_df["flow"].fillna(0.0)
		else:
			trade_df = pd.read_csv(bilateral_csv_path).copy()
			trade_df = trade_df[trade_df["year"] == year].copy()
			trade_df = trade_df.rename(columns={flow_col: "flow"})

		if aggregation_level == "iso3":
			mask = (
				trade_df["exp_ISO3"].astype(str).str.contains("RoW", na=False) |
				trade_df["imp_ISO3"].astype(str).str.contains("RoW", na=False)
			)
			trade_df = trade_df[~mask].copy()

		if drop_domestic:
			trade_df = trade_df[trade_df["exp_ISO3"] != trade_df["imp_ISO3"]].copy()

		# --- Handle Tariffs ---
		if trade_tariff_path is not None:
			tariff_df = pd.read_csv(trade_tariff_path).copy()
			tariff_df = tariff_df[tariff_df["year"] == year].copy()
			tariff_df = tariff_df.rename(columns={
				exporter_col: "exp_ISO3",
				importer_col: "imp_ISO3",
				tariff_file_col: "tariff_from_file"
			})
			
			trade_df = trade_df.merge(
				tariff_df[["exp_ISO3", "imp_ISO3", "year", "tariff_from_file"]], 
				on=["exp_ISO3", "imp_ISO3", "year"], 
				how="left"
			)

			if "tariff" in trade_df.columns:
				trade_df["tariff"] = trade_df["tariff_from_file"].fillna(trade_df["tariff"])
			else:
				trade_df["tariff"] = trade_df["tariff_from_file"]
			
			trade_df.drop(columns=["tariff_from_file"], inplace=True)

		# Final numeric cleaning and feature engineering for tariffs
		if "tariff" in trade_df.columns:
			trade_df["tariff"] = pd.to_numeric(trade_df["tariff"], errors="coerce").fillna(0)
			# Binary indicator for the 'wall' effect
			trade_df["is_taxed"] = (trade_df["tariff"] > 0).astype(int)
			# Scaled tariff to help convergence
			if trade_df["tariff"].max() > 0:
				trade_df["tariff_std"] = trade_df["tariff"] / trade_df["tariff"].max()

		# Pick which controls-file column feeds the regression as "dist_km"
		# (e.g. "dist_km_cepii", "dist_km_gdp", "dist_km_geo" -- whatever the
		# controls CSV carries). Everything downstream (including
		# compute_distance_from_centroids, which runs after this and
		# overwrites dist_km with a live centroid computation if enabled)
		# keeps referring to the single "dist_km" column, so this is the only
		# place that needs to know about distance_col.
		if distance_col != "dist_km":
			if distance_col not in trade_df.columns:
				raise ValueError(f"distance_col='{distance_col}' not found in controls_csv_path "
								  f"(columns present: {list(trade_df.columns)}).")
			trade_df["dist_km"] = trade_df[distance_col]

		# --- Distance Calculation ---
		if compute_distance_from_centroids:
			from haversine import haversine

			if centroid_source == 'flow':
				group_map = country_to_grouped_region
				if isinstance(group_map, str):
					with open(group_map, "r") as f:
						group_map = json.load(f)

				self._compute_flow_weighted_centroids(country_to_grouped_region=group_map, verbose=verbose)
				# Land-area fallback for labels with zero mass on this grid snapshot
				# (e.g. a country in the trade panel with no allocated cells that year).
				self._compute_country_centroids(year)

				def get_dist(exp, imp):
					c1 = self.exp_flow_centroids.get(exp, (np.nan, np.nan))
					if not np.isfinite(c1[0]):
						c1 = self.country_centroids.get(exp, (np.nan, np.nan))
					c2 = self.imp_flow_centroids.get(imp, (np.nan, np.nan))
					if not np.isfinite(c2[0]):
						c2 = self.country_centroids.get(imp, (np.nan, np.nan))
					if np.isnan(c1[0]) or np.isnan(c2[0]):
						return np.nan
					return haversine(c1, c2)
			else:
				self._compute_country_centroids(year)

				def get_dist(exp, imp):
					c1 = self.country_centroids.get(exp, (np.nan, np.nan))
					c2 = self.country_centroids.get(imp, (np.nan, np.nan))
					if np.isnan(c1[0]) or np.isnan(c2[0]):
						return np.nan
					return haversine(c1, c2)

			trade_df['dist_km'] = trade_df.apply(lambda row: get_dist(row['exp_ISO3'], row['imp_ISO3']), axis=1)

			if verbose:
				n_missing = trade_df['dist_km'].isna().sum()
				if n_missing:
					print(f"[distance] {n_missing}/{len(trade_df)} rows have no resolvable centroid "
						  f"(dropped downstream by log_dist.notna()).")

		if "dist_km" in trade_df.columns:
			trade_df["dist_km"] = pd.to_numeric(trade_df["dist_km"], errors="coerce")
			trade_df["dist_km"] = trade_df["dist_km"].clip(lower=min_positive_distance)

		# Standardize binary/dummy control columns
		for col in ["contig", "comlang", "pta", "common_language", "border"]:
			if col in trade_df.columns:
				trade_df[col] = pd.to_numeric(trade_df[col], errors="coerce").fillna(0)

		# gme requires 'exporter'/'importer' column names and pre-logged RHS variables
		trade_df['exporter'] = trade_df['exp_ISO3']
		trade_df['importer'] = trade_df['imp_ISO3']
		if 'dist_km' in trade_df.columns:
			trade_df['log_dist'] = np.log(trade_df['dist_km'].clip(lower=1.0))
		if 'tariff' in trade_df.columns:
			trade_df['log1p_tariff'] = np.log1p(trade_df['tariff'].clip(lower=0))

		self.country_gravity_df = trade_df.copy()

		if verbose:
			print(f"Prepared gravity dataset for {year}")
			print(f"Aggregation level: {aggregation_level}")
			print(f"Rows: {len(trade_df):,}")
			print(f"Positive flows: {(trade_df['flow'] > 0).sum():,}")
			print(f"Unique exporters: {trade_df['exp_ISO3'].nunique():,}")
			print(f"Unique importers: {trade_df['imp_ISO3'].nunique():,}")

		return trade_df

	def build_grid_kernel(
		self,
		beta_distance=None,
		beta_tariff=0.0,
		beta_border=0.0,
		beta_contig=0.0,
		distance_matrix=None,
		tariff_matrix=None,
		border_matrix=None,
		contig_matrix=None,
		epsilon=1e-12,
		normalize=True,
		verbose=False,
	):
		"""
		Build a grid-cell interaction kernel from bilateral friction coefficients.

		IMPORTANT:
		This kernel does NOT multiply by origin or destination masses.
		Those are imposed later by balancing to row/column marginals.

		Kernel form:
			K_ab = exp( beta_d * log(distance_ab)
					+ beta_t * log(1 + tariff_ab)
					+ beta_b * border_ab
					+ beta_c * contig_ab )

		Parameters
		----------
		beta_distance : float or None
			Distance coefficient from PPML. Usually negative.
			If None, tries to read from self.country_ppml_params["distance_coef"].
		beta_tariff : float
			Tariff coefficient.
		beta_border : float
			Border effect coefficient.
		beta_contig : float
			Contiguity effect coefficient.
		distance_matrix : np.ndarray or None
			Optional precomputed distance matrix with shape (n_out, n_in).
		tariff_matrix : np.ndarray or None
			Optional tariff matrix with shape (n_out, n_in).
		border_matrix : np.ndarray or None
			Optional border dummy matrix with shape (n_out, n_in).
		contig_matrix : np.ndarray or None
			Optional contiguity matrix with shape (n_out, n_in).
		epsilon : float
			Small constant to avoid log(0).
		normalize : bool
			Normalize kernel to mean 1 over positive entries.
		verbose : bool
			Print diagnostics.

		Returns
		-------
		np.ndarray
		"""
		out_coords_array = np.array(self.out_coords)
		in_coords_array = np.array(self.in_coords)

		if distance_matrix is None:
			distance_matrix = self._pairwise_haversine(out_coords_array, in_coords_array)

		distance_matrix = np.asarray(distance_matrix, dtype=float)
		distance_matrix = np.where(distance_matrix <= 0, np.nan, distance_matrix)

		if beta_distance is None:
			if not hasattr(self, "country_ppml_params"):
				raise ValueError("beta_distance not provided and no fitted PPML parameters found.")
			beta_distance = self.country_ppml_params["distance_coef"]

		log_kernel = beta_distance * np.log(distance_matrix + epsilon)

		if tariff_matrix is not None:
			tariff_matrix = np.asarray(tariff_matrix, dtype=float)
			log_kernel += beta_tariff * np.log1p(np.maximum(tariff_matrix, 0))

		if border_matrix is not None:
			border_matrix = np.asarray(border_matrix, dtype=float)
			log_kernel += beta_border * border_matrix

		if contig_matrix is not None:
			contig_matrix = np.asarray(contig_matrix, dtype=float)
			log_kernel += beta_contig * contig_matrix

		kernel = np.exp(log_kernel)
		kernel = np.nan_to_num(kernel, nan=0.0, posinf=0.0, neginf=0.0)

		if normalize:
			positive = kernel > 0
			if np.any(positive):
				kernel = kernel / kernel[positive].mean()

		self.ensemble = kernel.copy()
		self.kernel = kernel.copy()

		if verbose:
			print("Grid kernel built.")
			print(f"Shape: {kernel.shape}")
			print(f"Positive entries: {(kernel > 0).sum():,}")
			print(f"Distance coefficient used: {beta_distance:.4f}")
			if tariff_matrix is not None:
				print(f"Tariff coefficient used: {beta_tariff:.4f}")

		return kernel

	def balance_kernel_to_marginals(
		self,
		kernel=None,
		target_row_sums=None,
		target_col_sums=None,
		max_iters=500,
		tol=1e-8,
		verbose=False,
	):
		"""
		Balance a pre-built grid kernel to match origin and destination marginals.

		Solves:
			F_ab = A_a * K_ab * B_b
		such that row sums match outflow targets and column sums match inflow targets.

		Parameters
		----------
		kernel : np.ndarray or None
			Pre-built kernel. If None, uses self.ensemble.
		target_row_sums : np.ndarray or None
			Target origin outflows. If None, uses self.outflow_var from dataset.
		target_col_sums : np.ndarray or None
			Target destination inflows. If None, uses self.inflow_var from dataset.
		max_iters : int
			Maximum balancing iterations.
		tol : float
			Convergence tolerance.
		verbose : bool
			Print diagnostics.

		Returns
		-------
		np.ndarray
		"""
		if kernel is None:
			kernel = self.ensemble.copy()
		else:
			kernel = np.asarray(kernel, dtype=float).copy()

		if target_row_sums is None:
			target_row_sums = self.df.loc[self.out_coords][self.outflow_var].values.astype(float)
		if target_col_sums is None:
			target_col_sums = self.df.loc[self.in_coords][self.inflow_var].values.astype(float)

		if kernel.shape != (len(target_row_sums), len(target_col_sums)):
			raise ValueError("Kernel shape does not match target marginals.")

		if np.sum(kernel > 0) == 0:
			raise ValueError("Kernel has no positive entries. Balancing cannot proceed.")

		W = kernel.copy()
		A = np.ones(W.shape[0], dtype=float)
		B = np.ones(W.shape[1], dtype=float)

		for iteration in range(max_iters):
			# Row scaling
			row_sums = W.sum(axis=1)
			row_factors = np.divide(
				target_row_sums,
				row_sums,
				out=np.ones_like(target_row_sums),
				where=row_sums > 0
			)
			W *= row_factors[:, np.newaxis]
			A *= row_factors

			# Column scaling
			col_sums = W.sum(axis=0)
			col_factors = np.divide(
				target_col_sums,
				col_sums,
				out=np.ones_like(target_col_sums),
				where=col_sums > 0
			)
			W *= col_factors[np.newaxis, :]
			B *= col_factors

			row_error = np.max(np.abs(W.sum(axis=1) - target_row_sums))
			col_error = np.max(np.abs(W.sum(axis=0) - target_col_sums))

			if verbose and (iteration == 0 or (iteration + 1) % 25 == 0):
				print(
					f"Iter {iteration + 1}: "
					f"max row error = {row_error:.3e}, "
					f"max col error = {col_error:.3e}"
				)

			if max(row_error, col_error) < tol:
				if verbose:
					print(f"Balancing converged in {iteration + 1} iterations.")
				break

		self.flow = W.copy()
		self.balance_A = A.copy()
		self.balance_B = B.copy()

		if verbose:
			print("Balanced flow matrix stored in self.flow")
			print(f"Nonzero edges: {(self.flow > 0).sum():,}")
			print(f"Total flow: {self.flow.sum():,.6f}")

		return self.flow

	def truncate_flow(self, min_flow=1.0, renormalize=True, max_iters=50, tol=1e-6, verbose=False):
		"""
		Zero out flow-matrix entries below a physically meaningful floor.

		IPF never assigns an exact zero to a cell pair whose kernel value was
		nonzero, however microscopically small (e.g. 1e-28 tonnes, well below
		a single iron atom). Those aren't predictions — they're floating-point
		remainders of the balancing math, not real shipments. This removes
		them and restores exact marginal conservation on what remains.

		Call this AFTER balance_kernel_to_marginals / ipf_flows.

		Parameters
		----------
		min_flow : float
			Minimum physically meaningful flow, in the same units as
			self.flow (typically tonnes). Entries below this are zeroed.
		renormalize : bool
			If True, rescale the remaining nonzero entries with a short IPF
			pass so row/column sums still match the source and sink
			marginals exactly. The mass removed by truncation is negligible
			relative to the total, so this converges in a few iterations.
		max_iters, tol : renormalization IPF settings.
		verbose : bool

		Returns
		-------
		np.ndarray
		"""
		total_before = self.flow.sum()
		mask = self.flow < min_flow
		removed_mass = self.flow[mask].sum()
		n_removed = int(mask.sum())

		self.flow = np.where(mask, 0.0, self.flow)

		if verbose:
			pct = removed_mass / total_before * 100 if total_before > 0 else 0.0
			print(f"Truncated {n_removed:,} cell-pairs below {min_flow} tonnes "
				  f"({pct:.2e}% of total mass).")

		if renormalize and n_removed > 0:
			target_row_sums = self.df.loc[self.out_coords][self.outflow_var].values.astype(float)
			target_col_sums = self.df.loc[self.in_coords][self.inflow_var].values.astype(float)
			W = self.flow.copy()
			iteration = 0
			for iteration in range(max_iters):
				row_sums = W.sum(axis=1)
				row_factors = np.divide(target_row_sums, row_sums,
										 out=np.ones_like(target_row_sums), where=row_sums > 0)
				W *= row_factors[:, np.newaxis]

				col_sums = W.sum(axis=0)
				col_factors = np.divide(target_col_sums, col_sums,
										 out=np.ones_like(target_col_sums), where=col_sums > 0)
				W *= col_factors[np.newaxis, :]

				row_error = np.max(np.abs(W.sum(axis=1) - target_row_sums))
				col_error = np.max(np.abs(W.sum(axis=0) - target_col_sums))
				if max(row_error, col_error) < tol:
					break
			self.flow = W
			if verbose:
				print(f"Renormalized in {iteration + 1} iterations; "
					  f"max row error={row_error:.3e}, max col error={col_error:.3e}")

		return self.flow

	def build_grid_tariff_matrix(
		self,
		trade_tariff_path,
		year,
		exporter_col="iso2",
		importer_col="iso1",
		tariff_col="tariff",
		fill_value=0.0,
		normalize=False,
		verbose=False,
	):
		"""
		Build a grid-cell tariff matrix by mapping each origin/destination cell
		to its country and then assigning the country-pair tariff.

		Returns
		-------
		np.ndarray
		"""
		self._label_all_nodes(year)

		tariff_df = pd.read_csv(trade_tariff_path).copy()
		tariff_df = tariff_df[tariff_df["year"] == year].copy()

		required = {exporter_col, importer_col, tariff_col}
		missing = required - set(tariff_df.columns)
		if missing:
			raise ValueError(f"Missing tariff columns: {missing}")

		tariff_lookup = tariff_df.set_index([exporter_col, importer_col])[tariff_col].to_dict()

		mat = np.full((len(self.out_coords), len(self.in_coords)), fill_value, dtype=float)

		for i, out_coord in enumerate(self.out_coords):
			exp_iso = self.out_iso3_dict[out_coord]
			for j, in_coord in enumerate(self.in_coords):
				imp_iso = self.in_iso3_dict[in_coord]
				mat[i, j] = tariff_lookup.get((exp_iso, imp_iso), fill_value)

		if normalize and np.nanmax(mat) > 0:
			mat = mat / np.nanmax(mat)

		self.grid_tariff_matrix = mat.copy()

		if verbose:
			print("Grid tariff matrix built.")
			print(f"Shape: {mat.shape}")
			print(f"Min tariff: {np.nanmin(mat):.4f}")
			print(f"Max tariff: {np.nanmax(mat):.4f}")

		return mat

	## Multi-year PPML fit
	def fit_country_ppml_train(
		self,
		bilateral_csv_path,
		train_years,
		flow_col="tonnes",
		controls_csv_path=None,
		controls_merge_cols=("exp_ISO3", "imp_ISO3", "year"),
		trade_tariff_path=None,
		exporter_col='iso2',
		importer_col='iso1',
		tariff_file_col='tariff',
		compute_distance_from_centroids=False,
		centroid_source='flow',   # "flow" (mass-weighted from this grid) or "land_area"
		country_to_grouped_region=None,   # dict, or path to grouped_region.json; needed to resolve RoW labels
		distance_col="dist_km_geo",   # which controls_csv_path column to use: "dist_km_cepii", "dist_km_gdp", "dist_km_geo" (default), or "dist_km" for an older single-column controls file
		tariff_col="tariff",
		extra_bilateral_terms=None,
		drop_domestic=True,
		use_exporter_fe=True,
		use_importer_fe=True,
		aggregation_level="all",
		verbose=False,
	):
		import pandas as pd
		import numpy as np

		if isinstance(country_to_grouped_region, str):
			with open(country_to_grouped_region, "r") as f:
				country_to_grouped_region = json.load(f)

		dfs = []
		for year in train_years:
			df_y = self.prepare_country_gravity_data(
				bilateral_csv_path=bilateral_csv_path,
				year=year,
				flow_col=flow_col,
				controls_csv_path=controls_csv_path,
				controls_merge_cols=controls_merge_cols,
				trade_tariff_path=trade_tariff_path,
				exporter_col=exporter_col,
				importer_col=importer_col,
				tariff_file_col=tariff_file_col,
				compute_distance_from_centroids=compute_distance_from_centroids,
				centroid_source=centroid_source,
				country_to_grouped_region=country_to_grouped_region,
				drop_domestic=drop_domestic,
				distance_col=distance_col,
				aggregation_level=aggregation_level,
				verbose=False,
			)
			dfs.append(df_y)

		reg_df = pd.concat(dfs, ignore_index=True)

		# log_dist is pre-computed in prepare_country_gravity_data
		if 'log_dist' not in reg_df.columns:
			raise ValueError("'log_dist' not found — ensure dist_km is in controls CSV.")

		reg_df = reg_df[reg_df["flow"].notna()].copy()
		reg_df = reg_df[reg_df["log_dist"].notna()].copy()

		# Build RHS variable list (all pre-logged/pre-computed)
		rhs_vars = ['log_dist']
		if tariff_col is not None and 'log1p_tariff' in reg_df.columns and reg_df['log1p_tariff'].notna().any():
			rhs_vars.append('log1p_tariff')
		if extra_bilateral_terms:
			for term in extra_bilateral_terms:
				if term not in reg_df.columns:
					raise ValueError(f"extra_bilateral_terms: '{term}' not in data.")
				rhs_vars.append(term)

		# Fixed effects
		fe_list = []
		if use_exporter_fe:
			fe_list.append('exporter')
		if use_importer_fe:
			fe_list.append('importer')

		est_data = gme.EstimationData(
			data_frame=reg_df,
			imp_var_name='importer',
			exp_var_name='exporter',
			year_var_name='year',
			trade_var_name='flow',
		)

		gme_model = gme.EstimationModel(
			estimation_data=est_data,
			lhs_var='flow',
			rhs_var=rhs_vars,
			fixed_effects=fe_list,
			drop_intratrade=drop_domestic,
			std_errors='HC1',
			drop_missing=True,
			full_results=True,
		)
  
		gme_model.estimate()
		results = gme_model.results_dict['all']

		# Diagnostic only — check once, then remove:
		print("GME param names (first 20):")
		for k in results.params.index[:20]:
			print(" ", k)

		params = {
			"formula": f"flow ~ {' + '.join(rhs_vars)} + FE({', '.join(fe_list)})",
			"n_obs": int(results.nobs),
			"distance_coef": float(results.params.get('log_dist', np.nan)),
			"tariff_coef": float(results.params.get('log1p_tariff', np.nan)),
			"all_params": results.params.to_dict(),
		}
  
		self.country_ppml_results = results
		self.country_ppml_params = params
		self.country_gravity_fit_df = reg_df.copy()

		if verbose:
			print("Train years:", train_years)
			print("Rows used:", len(reg_df))
			print("RHS vars:", rhs_vars)
			print("Fixed effects:", fe_list)
			print(results.summary())

		return results, params

	## Extract FE for use in grid kernel
	def get_ppml_fixed_effect_maps(self):
		params = self.country_ppml_results.params

		exp_fe = {}
		imp_fe = {}

		for k, v in params.items():
			if k.startswith("exporter_fe_"):
				label = k.replace("exporter_fe_", "")
				exp_fe[label] = v
			elif k.startswith("importer_fe_"):
				label = k.replace("importer_fe_", "")
				imp_fe[label] = v

		return exp_fe, imp_fe

	def _grid_bilateral_matrix(self, out_iso, in_iso, pair_lookup, default=0.0):
		"""
		Broadcast an (exp_ISO3, imp_ISO3) -> value lookup onto the full
		(out_cell, in_cell) grid without an O(n_out * n_in) Python loop.
		Many grid cells share the same country label, so we resolve the
		lookup once per unique country pair and index back out.
		"""
		out_iso_arr = np.asarray(out_iso)
		in_iso_arr = np.asarray(in_iso)

		uniq_out, out_idx = np.unique(out_iso_arr, return_inverse=True)
		uniq_in, in_idx = np.unique(in_iso_arr, return_inverse=True)

		small = np.full((len(uniq_out), len(uniq_in)), default, dtype=float)
		out_pos = {c: i for i, c in enumerate(uniq_out)}
		in_pos = {c: i for i, c in enumerate(uniq_in)}
		for (e, m), v in pair_lookup.items():
			oi = out_pos.get(e)
			ii = in_pos.get(m)
			if oi is not None and ii is not None:
				small[oi, ii] = v

		return small[out_idx][:, in_idx]

	## Build grid kernel from PPML, with optional FE
	def build_grid_kernel_from_ppml(
		self,
		year,
		trade_tariff_path=None,
		exporter_col='iso2',
		importer_col='iso1',
		tariff_col='tariff',
		bilateral_controls_path=None,
		extra_bilateral_terms=None,
		controls_exporter_col='exp_ISO3',
		controls_importer_col='imp_ISO3',
		country_to_grouped_region=None,   # dict, or path to grouped_region.json
		distance_source='grid',           # "grid" (per-cell haversine) or "country" (reuse the PPML fit's own distance)
		country_distance_df=None,         # e.g. fn_train.country_gravity_fit_df; required if distance_source="country"
		country_distance_col="dist_km_cepii",   # which column of country_distance_df to read -- match whatever column distance_col trained on (e.g. "distw" for a raw CEPII column, "dist_km_geo", "dist_km_gdp")
		include_fixed_effects=True,
		fill_missing_fe=0.0,
		epsilon=1e-12,
		self_distance='geometric',        # "geometric" (mean-distance-within-cell estimate for source==sink cells) or "zero" (old: kernel weight forced to 0)
		internal_distance_factor=0.67,    # geometric self-distance = factor * sqrt(cell_area / pi); 0.67 is CEPII's own-distance constant
		verbose=False,
	):
		import numpy as np
		import pandas as pd

		if not hasattr(self, "country_ppml_params"):
			raise ValueError("Run fit_country_ppml_train first.")
		if distance_source not in ("grid", "country"):
			raise ValueError("distance_source must be 'grid' or 'country'")

		beta_d = self.country_ppml_params["distance_coef"]
		beta_t = self.country_ppml_params["tariff_coef"]
		all_params = self.country_ppml_params.get("all_params", {})

		# country labels for each node
		self._label_all_nodes(year)
		out_iso = [self.out_iso3_dict[c] for c in self.out_coords]
		in_iso = [self.in_iso3_dict[c] for c in self.in_coords]

		# _label_all_nodes returns INDIVIDUAL ISO3 codes (from ds_country), but
		# the PPML fixed effects / tariff / extra bilateral terms below are all
		# keyed by the Z-matrix's 32 GROUPED regions (e.g. "RoW Africa"). Any
		# country that's a RoW member would silently miss every lookup and
		# fall back to 0.0 (i.e. lose its real fitted FE entirely) without this
		# remap. Countries absent from the mapping (or with no mapping at all)
		# pass through unchanged.
		if isinstance(country_to_grouped_region, str):
			with open(country_to_grouped_region, "r") as f:
				country_to_grouped_region = json.load(f)
		if country_to_grouped_region:
			out_iso_lookup = [country_to_grouped_region.get(x, x) for x in out_iso]
			in_iso_lookup = [country_to_grouped_region.get(x, x) for x in in_iso]
		else:
			out_iso_lookup = out_iso
			in_iso_lookup = in_iso

		if distance_source == 'country':
			# Reuse the exact per-country-pair distance value the PPML fit
			# actually saw (self.country_gravity_fit_df / fn_train's, passed
			# in as country_distance_df), instead of a fresh grid-cell
			# haversine computation. Every cell belonging to a given
			# exporter-importer pair gets that one shared value, so beta_d
			# is applied to the same distance metric it was estimated on —
			# no PPML/kernel distance mismatch. Pairs absent from the fit
			# (e.g. dropped domestic pairs) fall back to grid haversine.
			if country_distance_df is None:
				raise ValueError("distance_source='country' requires country_distance_df "
								  "(e.g. fn_train.country_gravity_fit_df).")
			dist_col = country_distance_col if country_distance_col in country_distance_df.columns else None
			if dist_col is None:
				raise ValueError(f"country_distance_df has no '{country_distance_col}' column.")

			df_y = country_distance_df[country_distance_df["year"] == year]
			dist_lookup = df_y.set_index(["exp_ISO3", "imp_ISO3"])[dist_col].to_dict()

			distance_matrix = self._grid_bilateral_matrix(out_iso_lookup, in_iso_lookup, dist_lookup, default=np.nan)
			fallback = self._pairwise_haversine(np.array(self.out_coords), np.array(self.in_coords))
			distance_matrix = np.where(np.isnan(distance_matrix), fallback, distance_matrix)
			if verbose:
				n_fallback = int(np.isnan(self._grid_bilateral_matrix(out_iso_lookup, in_iso_lookup, dist_lookup, default=np.nan)).sum())
				print(f"distance_source='country': {n_fallback}/{distance_matrix.size} cell-pairs "
					  f"fell back to grid haversine (no matching fitted pair, e.g. domestic).")
		else:
			distance_matrix = self._pairwise_haversine(np.array(self.out_coords), np.array(self.in_coords))

		if self_distance not in ("geometric", "zero"):
			raise ValueError("self_distance must be 'geometric' or 'zero'")

		# A cell that is simultaneously a source and a sink (out_coords[i] ==
		# in_coords[j]) gets haversine distance exactly 0 -- this happens for
		# every cell with both real outflow and real inflow, not an edge case.
		# log(0) is undefined; letting it fall through to NaN (self_distance=
		# "zero", the old behavior) forces exp(log_kernel) -> nan_to_num ->
		# exactly 0 for that cell, i.e. it can never retain any of its own
		# flow, and balance_kernel_to_marginals (multiplicative IPF) can never
		# turn that 0 into something nonzero afterward. self_distance=
		# "geometric" (default) instead gives self-loop cells a small,
		# latitude-dependent, strictly positive distance -- the mean distance
		# within a region of that cell's own real area (same formula CEPII
		# uses for a country's internal distance, applied here to the grid
		# cell itself since no control file has a distance entry for a single
		# cell).
		self_loop_mask = distance_matrix <= 0
		n_self_loops = int(self_loop_mask.sum())
		if self_distance == "geometric" and n_self_loops:
			out_lats_all = np.array(sorted({c[0] for c in self.out_coords}))
			out_lons_all = np.array(sorted({c[1] for c in self.out_coords}))
			dlat = float(np.min(np.diff(out_lats_all))) if len(out_lats_all) > 1 else 1.0
			dlon = float(np.min(np.diff(out_lons_all))) if len(out_lons_all) > 1 else 1.0

			out_lat = np.array([c[0] for c in self.out_coords], dtype=float)
			internal_dist = self._cell_internal_distance(
				out_lat, dlat=dlat, dlon=dlon, factor=internal_distance_factor
			)
			distance_matrix = np.where(self_loop_mask, internal_dist[:, None], distance_matrix)
			if verbose:
				print(f"[self-distance] {n_self_loops}/{distance_matrix.size} cell-pairs are "
					  f"source==sink self-loops; assigned geometric internal distance "
					  f"(0.67*sqrt(cell_area/pi) = {internal_dist.min():.3f}-{internal_dist.max():.3f} km, "
					  f"varies by latitude, grid spacing inferred as {dlat}x{dlon} deg) instead of 0.")
		elif verbose and n_self_loops:
			print(f"[self-distance] {n_self_loops}/{distance_matrix.size} source==sink self-loop "
				  f"cell-pairs -> NaN -> kernel weight forced to 0 (self_distance='zero').")

		# Safety net: still catches any genuinely missing/non-positive distance
		# and routes it to NaN so it drops out of the kernel via nan_to_num
		# below rather than blowing up the log.
		distance_matrix = np.where(distance_matrix <= 0, np.nan, distance_matrix)

		# tariff matrix
		tariff_matrix = np.zeros((len(self.out_coords), len(self.in_coords)))
		if trade_tariff_path is not None:
			tariff_df = pd.read_csv(trade_tariff_path).copy()
			tariff_df = tariff_df[tariff_df["year"] == year].copy()
			tariff_df = tariff_df.rename(columns={
				exporter_col: "exp_ISO3",
				importer_col: "imp_ISO3",
				tariff_col: "tariff"
			})
			tariff_lookup = tariff_df.set_index(["exp_ISO3", "imp_ISO3"])["tariff"].to_dict()
			tariff_matrix = self._grid_bilateral_matrix(out_iso_lookup, in_iso_lookup, tariff_lookup, default=0.0)

		log_kernel = beta_d * np.log(distance_matrix + epsilon)
		if np.isfinite(beta_t):
			log_kernel += beta_t * np.log1p(np.maximum(tariff_matrix, 0))

		# Extra bilateral dummies (comlang, contig, pta, ...) fit alongside
		# distance/tariff in fit_country_ppml_train. Applied directly (not
		# logged) since that's how they entered the PPML regression.
		applied_terms = []
		if extra_bilateral_terms:
			if bilateral_controls_path is None:
				raise ValueError("extra_bilateral_terms given but bilateral_controls_path is None.")

			controls_df = pd.read_csv(bilateral_controls_path).copy()
			controls_df = controls_df[controls_df["year"] == year].copy()
			controls_df = controls_df.rename(columns={
				controls_exporter_col: "exp_ISO3",
				controls_importer_col: "imp_ISO3",
			})

			for term in extra_bilateral_terms:
				beta_term = all_params.get(term)
				if beta_term is None or not np.isfinite(beta_term):
					if verbose:
						print(f"Skipping '{term}': no fitted coefficient found in country_ppml_params.")
					continue
				if term not in controls_df.columns:
					raise ValueError(f"'{term}' not found in bilateral_controls_path columns.")

				term_lookup = controls_df.set_index(["exp_ISO3", "imp_ISO3"])[term].to_dict()
				term_matrix = self._grid_bilateral_matrix(out_iso_lookup, in_iso_lookup, term_lookup, default=0.0)
				log_kernel += beta_term * term_matrix
				applied_terms.append(term)

				if verbose:
					print(f"Applied bilateral term '{term}': coef={beta_term:.4f}, "
						  f"nonzero cell-pairs={int((term_matrix != 0).sum())}")

		if include_fixed_effects:
			exp_fe_map, imp_fe_map = self.get_ppml_fixed_effect_maps()

			exp_fe_vec = np.array([exp_fe_map.get(x, fill_missing_fe) for x in out_iso_lookup])
			imp_fe_vec = np.array([imp_fe_map.get(x, fill_missing_fe) for x in in_iso_lookup])

			log_kernel += exp_fe_vec[:, None]
			log_kernel += imp_fe_vec[None, :]

		kernel = np.exp(log_kernel)
		kernel = np.nan_to_num(kernel, nan=0.0, posinf=0.0, neginf=0.0)

		self.kernel = kernel.copy()
		self.ensemble = kernel.copy()

		if verbose:
			print("Kernel built from PPML.")
			print("include_fixed_effects =", include_fixed_effects)
			print("self_distance =", self_distance)
			print("distance coef =", beta_d)
			print("tariff coef =", beta_t)
			if applied_terms:
				print("extra bilateral terms applied =", applied_terms)

		return kernel

	## Model A: PPML + FE, no IPF
	def predict_flows_no_ipf(self, kernel=None, scale_to_total=True, verbose=False):
		import numpy as np

		if kernel is None:
			kernel = self.kernel.copy()

		flow = kernel.copy()

		if scale_to_total:
			total_target = self.ds[self.outflow_var].sum().item()
			total_kernel = flow.sum()
			if total_kernel > 0:
				flow = flow * (total_target / total_kernel)

		self.flow = flow

		if verbose:
			print("Predicted flow matrix created without IPF.")
			print("Total flow:", self.flow.sum())

		return self.flow

	## Algorithm Methods ##

	def gravity_model(self, distance='pairwise_haversine', threshold_percentile=100, trade_tariff_path=None, year=None, mode='exponential', tariff_weight_factor=1.0, alpha=1.0, a=2.0, b=10, c=0.3, verbose=False):
		if verbose:
			if threshold_percentile < 100:
				print(f"Running Gravity Model with thresholding at {threshold_percentile}% of possible edges...")
			else:
				print("Running Gravity Model...")
		self.ensemble[:] = 0  # Reset

		inflow_values = self.df.loc[self.in_coords][self.inflow_var].values  # shape (I,)
		outflow_values = self.df.loc[self.out_coords][self.outflow_var].values  # shape (O,)

		in_coords_array = np.array(self.in_coords)  # shape (I, 2)
		out_coords_array = np.array(self.out_coords)  # shape (O, 2)

		if distance == 'pairwise_haversine':
			distances = self._pairwise_haversine(out_coords_array, in_coords_array)  # shape (O, I)
			distances[distances == 0] = np.nan  # prevent divide-by-zero
		elif distance == 'tariff':
			distances = self._distance_tariff(trade_tariff_path, year, tariff_weight_factor, mode, alpha, a, b, c, verbose)

		# Calculate gravity matrix g = G * m_o * m_i / d
		gravity_matrix = np.outer(outflow_values, inflow_values) / distances  # shape (O, I)
		gravity_matrix = np.nan_to_num(gravity_matrix)  # replace nan with 0
		if verbose:
			print(f"Edges after gravity calculation: {np.sum(gravity_matrix > 0)}")

		# Apply threshold if specified
		if threshold_percentile < 100:
			# Step 1: For each node, keep its strongest connections
			thresholded_gravity_matrix = np.zeros_like(gravity_matrix)
			
			# For each outflow node, keep its strongest connections
			for i in range(len(self.out_coords)):
				row = gravity_matrix[i, :]
				if np.any(row > 0):
					threshold = np.percentile(row[row > 0], 100 - threshold_percentile)
					thresholded_gravity_matrix[i, :] = np.where(row >= threshold, row, 0)
			
			# For each inflow node, keep its strongest connections
			for j in range(len(self.in_coords)):
				col = gravity_matrix[:, j]
				if np.any(col > 0):
					threshold = np.percentile(col[col > 0], 100 - threshold_percentile)
					thresholded_gravity_matrix[:, j] = np.maximum(thresholded_gravity_matrix[:, j], 
						np.where(col >= threshold, col, 0))
			
			# Step 2: Edge Data Analysis
			total_flow_mass = np.sum(gravity_matrix)
			nonzero_flow_mass = np.sum(thresholded_gravity_matrix[thresholded_gravity_matrix > 0])
			if verbose:
				print(f"After thresholding there are {np.sum(thresholded_gravity_matrix > 0)} edges containing {nonzero_flow_mass/total_flow_mass:.1%} of total flow mass")

			# Step 3: Node Analysis
			nonzero_rows = np.any(thresholded_gravity_matrix > 0, axis=1)
			nonzero_cols = np.any(thresholded_gravity_matrix > 0, axis=0)
			num_nodes = np.sum(nonzero_rows) + np.sum(nonzero_cols)
			if verbose:
				print(f"Number of nodes after thresholding: {num_nodes}")

			# Calculate flow contained in remaining nodes
			total_inflow = np.sum(inflow_values)
			total_outflow = np.sum(outflow_values)
			inflow_contained = np.sum(inflow_values[nonzero_cols])
			outflow_contained = np.sum(outflow_values[nonzero_rows])
			if verbose:
				print(f"Percent of inflow contained in remaining nodes: {inflow_contained/total_inflow:.1%}")
				print(f"Percent of outflow contained in remaining nodes: {outflow_contained/total_outflow:.1%}")

			gravity_matrix = thresholded_gravity_matrix

		self.ensemble = gravity_matrix
		if verbose:
			print("Gravity Model Complete. Ensemble Generated.")

	def ipf_flows(self, max_iters=100, tol=1e-6, verbose=False):
		"""
		Apply Iterative Proportional Fitting to match row and column sums.
		This method preserves the relative weights of the non-zero entries while
		matching the target row and column sums.
		"""
		if verbose:
			print("Running IPF...")
			print(f"Initial edges in ensemble: {np.sum(self.ensemble > 0)}")
		
		# Get target row and column sums
		target_row_sums = self.df.loc[self.out_coords][self.outflow_var].values
		target_col_sums = self.df.loc[self.in_coords][self.inflow_var].values
		
		# Initialize working matrix
		W = self.ensemble.copy()
		
		# Ensure we have non-zero entries for IPF
		if np.sum(W > 0) == 0:
			raise ValueError("No non-zero entries in ensemble matrix. IPF cannot proceed.")
		
		for iteration in range(max_iters):
			# Row scaling
			row_sums = W.sum(axis=1)
			row_sums[row_sums == 0] = 1  # prevent divide by zero
			W = W * (target_row_sums[:, np.newaxis] / row_sums[:, np.newaxis])
			
			# Column scaling
			col_sums = W.sum(axis=0)
			col_sums[col_sums == 0] = 1  # prevent divide by zero
			W = W * (target_col_sums[np.newaxis, :] / col_sums[np.newaxis, :])
			
			# Check convergence
			row_error = np.max(np.abs(W.sum(axis=1) - target_row_sums))
			col_error = np.max(np.abs(W.sum(axis=0) - target_col_sums))
			
			if max(row_error, col_error) < tol:
				if verbose:
					print(f"IPF converged in {iteration + 1} iterations")
				break
		
		self.flow = W
		if verbose:
			print(f"IPF complete. Flow matrix generated with {np.sum(self.flow > 0)} edges.")


	def _get_node_iso3s(self, year, threshold=1e-9):
		# slice once
		if year > 2023:
			ds_slice = self.ds_country.sel(time="2023-01-01")
		else:
			ts = np.datetime64(f"{year}-01-01")
			ds_slice = self.ds_country.sel(time=ts)

		# stack once
		da_iso3 = ds_slice.to_array(dim="ISO3")

		def _pick(lat, lon):
			return da_iso3.sel(lat=lat, lon=lon, method="nearest").idxmax(dim="ISO3").item()

		exp_ISO3 = [_pick(lat, lon) for lat, lon in self.out_coords]
		imp_ISO3 = [_pick(lat, lon) for lat, lon in self.in_coords]

		# Keep only meaningful flows, not every tiny positive numerical value
		out_idx, in_idx = np.where(self.flow > threshold)

		records = []
		for o, i in zip(out_idx, in_idx):
			records.append({
				"exporter": exp_ISO3[o],
				"importer": imp_ISO3[i],
				"flow": self.flow[o, i],
				"year": year
			})

		return pd.DataFrame(records)

	def _group_iso3(self, json_path, trade_df):
		with open(json_path, 'r') as f:
			country_to_grouped_region = json.load(f)

		# Map to grouped region; fall back to original ISO3 for unmapped countries
		trade_df['exp_ISO3'] = (
			trade_df['exporter'].map(country_to_grouped_region)
			.fillna(trade_df['exporter'])
		)
		trade_df['imp_ISO3'] = (
			trade_df['importer'].map(country_to_grouped_region)
			.fillna(trade_df['importer'])
		)

		# Aggregate to grouped region pairs
		grouped_df = (
			trade_df
			.groupby(['exp_ISO3', 'imp_ISO3'], as_index=False)['total_flow']
			.sum()
			.rename(columns={'total_flow': 'tonnes'})
		)
		return grouped_df

	def bilateral_flow(self, year, json_path=None):
		edge_df = self._get_node_iso3s(year)
		trade_df = (edge_df.groupby(["exporter", "importer", "year"], as_index=False)["flow"].sum().rename(columns={"flow": "total_flow"}))
		if json_path:
			trade_df = self._group_iso3(json_path, trade_df)
			trade_df["year"] = year
		else:
			trade_df = trade_df.rename(columns={
				"exporter": "exp_ISO3",
				"importer": "imp_ISO3",
				"total_flow": "tonnes",
			})
		self.bilateral_df = trade_df.copy()
		return self.bilateral_df

	def validate_bilateral(
		self,
		bilateral_csv_path,
		year,
		column='tonnes',
		x_log=False,
		y_log=False,
		rm_outliers=False,
		title="Recorded vs Modelled Trade",
		x_label="Recorded",
		y_label="Modelled",
		xmax=None,
		ymax=None,
		fontsize=12,
		ax=None,
		scatter_color="#1f4e79",
		point_size=18,
		point_alpha=0.55,
		show_factor_bands=True,
		factor_bands=(2, 5),
		show_fit_line=False,
		annotate=True,
		panel_label=None,
		output_dir=None,
		filename=None,
		use_mass_share=False,
		plot=True,   # False skips plt.show() (figure is still built/closed, to compute metrics) -- use for repeated/looped calls, e.g. run_spec_comparison
	):
		raw_df = pd.read_csv(bilateral_csv_path)
		raw_df = raw_df[raw_df["year"] == year].copy()
		self.year = year

		pred_df = self.bilateral_df.copy()

		# 1) filter to the correct year and standardize column names
		raw_y = raw_df.rename(columns={column: 'raw_tonnes'})
		pred_y = pred_df[pred_df.year == year].copy().rename(columns={'tonnes': 'pred_tonnes'})

		# 2) merge on matched bilateral pairs only
		val_df = pd.merge(
			raw_y,
			pred_y,
			on=['exp_ISO3', 'imp_ISO3', 'year'],
			how='inner'
		)

		# 3) optional mass-share columns, created AFTER merge
		# This guarantees shares are computed only over matched pairs
		raw_total = val_df['raw_tonnes'].sum()
		pred_total = val_df['pred_tonnes'].sum()

		if raw_total <= 0 or pred_total <= 0:
			raise ValueError(
				f"Cannot compute validation shares because matched raw_total={raw_total} "
				f"and pred_total={pred_total}."
			)

		val_df['raw_share'] = val_df['raw_tonnes'] / raw_total
		val_df['pred_share'] = val_df['pred_tonnes'] / pred_total

		# Sanity checks
		if abs(val_df['raw_share'].sum() - 1) > 1e-10:
			raise ValueError("raw_share does not sum to 1.")

		if abs(val_df['pred_share'].sum() - 1) > 1e-10:
			raise ValueError("pred_share does not sum to 1.")

		# 4) label for annotation
		val_df['ISO3'] = val_df['exp_ISO3'] + '→' + val_df['imp_ISO3']
		self.val_df = val_df

		# 5) choose validation columns
		if use_mass_share:
			x_col = 'raw_share'
			y_col = 'pred_share'

			if x_label == "Recorded":
				x_label = "Recorded trade share"

			if y_label == "Modelled":
				y_label = "Modelled trade share"
		else:
			x_col = 'raw_tonnes'
			y_col = 'pred_tonnes'

		# 6) plot
		metrics, fig = self._scatterplot(
			val_df,
			x_col=x_col,
			y_col=y_col,
			x_log=x_log,
			y_log=y_log,
			rm_outliers=rm_outliers,
			title=title,
			x_label=x_label,
			y_label=y_label,
			xmax=xmax,
			ymax=ymax,
			fontsize=fontsize,
			ax=ax,
			scatter_color=scatter_color,
			point_size=point_size,
			point_alpha=point_alpha,
			show_factor_bands=show_factor_bands,
			factor_bands=factor_bands,
			show_fit_line=show_fit_line,
			annotate=annotate,
			panel_label=panel_label,
		)

		# 7) save figure
		if output_dir or filename:
			filename = filename or f"trade_validation_{year}.png"
			root, ext = os.path.splitext(filename)
			if not ext:
				ext = ".png"
				filename = root + ext

			save_path = os.path.join(output_dir if output_dir else os.getcwd(), filename)
			fig.savefig(save_path, dpi=600, bbox_inches='tight', format=ext.lstrip('.'))

		if plot:
			plt.show()
		plt.close(fig)

		df_metrics = pd.DataFrame([metrics])
		df_metrics['Year'] = year
		df_metrics['validation_type'] = 'mass_share' if use_mass_share else 'absolute_mass'

		self.df_metrics = df_metrics

		return val_df, df_metrics

	def plot_weighted_validation(self, df, title="Stage 1: Global Fe Flow Data Comparison",
								  output_dir=None, filename=None):
		"""
		Mass-weighted scatter that emphasises the industrial core.

		Companion to validate_bilateral: pass the val_df it returns (or
		self.val_df), which carries the 'raw_tonnes'/'pred_tonnes' columns
		this expects.

		Leads the metrics box with mass-allocation accuracy (2x, 5x) rather
		than log-R2, since most of the trade mass sits on a handful of
		corridors — a few large corridors landing close to the 1:1 line
		matters more than the many small, noisy ones. Bubble colour bands
		(within 2x / 2-5x / >5x) and the inset cumulative-mass curve make
		that same 2x/5x threshold visually and quantitatively inspectable.
		"""
		from matplotlib.lines import Line2D

		# 1. Clean and log-transform
		df_clean = df[(df['raw_tonnes'] > 0) & (df['pred_tonnes'] > 0)].copy()
		raw  = df_clean['raw_tonnes'].values
		pred = df_clean['pred_tonnes'].values
		x = np.log10(raw)
		y = np.log10(pred)

		# 2. Mass-weighted R2 on raw tonnes
		weights  = raw / raw.sum()
		y_bar_w  = np.average(raw, weights=weights)
		ss_tot_w = np.sum(weights * (raw - y_bar_w) ** 2)
		ss_res_w = np.sum(weights * (raw - pred) ** 2)
		w_r2     = 1 - (ss_res_w / ss_tot_w)

		# 3. Per-point fold error + mass within factor bands
		log_ratio  = y - x                          # log10(pred / raw)
		fold_err   = 10 ** np.abs(log_ratio)         # multiplicative error
		total_mass = raw.sum()
		mass_within = {}
		for factor in (2, 5):
			mask = np.abs(log_ratio) <= np.log10(factor)
			mass_within[factor] = raw[mask].sum() / total_mass * 100

		# 4. Per-point colours by error band
		bubble_colors = np.where(fold_err <= 2, '#1f4e79',       # dark:  within 2x
						 np.where(fold_err <= 5, '#5b9bd5',      # mid:   2-5x
												  '#bfbfbf'))    # grey:  >5x

		# 5. Square axis limits so the 1:1 line is truly diagonal
		lims = [min(x.min(), y.min()) - 1, max(x.max(), y.max()) + 1]

		# 6. Main scatter
		fig, ax = plt.subplots(figsize=(7, 7), dpi=300)
		sizes = (raw / raw.max()) * 1000 + 10
		ax.scatter(x, y, s=sizes, alpha=0.55, c=bubble_colors,
				   edgecolors='white', linewidth=0.5, zorder=3)

		# 1:1 line and ±2×, ±5× bands
		ax.plot(lims, lims, color='black', lw=1.5, ls='-', zorder=4)
		for factor, color, ls in [(2, '#e07b00', '--'), (5, '#5555cc', ':')]:
			offset = np.log10(factor)
			ax.plot(lims, [l + offset for l in lims], color=color, lw=0.9, ls=ls, zorder=2)
			ax.plot(lims, [l - offset for l in lims], color=color, lw=0.9, ls=ls, zorder=2)

		ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect('equal')

		# 7. Metrics box — leads with mass-allocation accuracy
		textstr = '\n'.join((
			f'Mass within 2× = {mass_within[2]:.1f}%',
			f'Mass within 5× = {mass_within[5]:.1f}%',
			f'Mass-weighted $R^2$ = {w_r2:.3f}',
			f'$n$ = {len(df_clean)}',
		))
		ax.text(0.04, 0.96, textstr, transform=ax.transAxes, fontsize=11,
				verticalalignment='top', family='monospace',
				bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
						  edgecolor='#cccccc', alpha=0.9))

		# 8. Combined legend: reference lines + bubble-colour meaning
		legend_elems = [
			Line2D([0], [0], color='black',   lw=1.5, label='1:1'),
			Line2D([0], [0], color='#e07b00', lw=0.9, ls='--', label='±2×'),
			Line2D([0], [0], color='#5555cc', lw=0.9, ls=':',  label='±5×'),
			Line2D([0], [0], marker='o', color='w', markerfacecolor='#1f4e79',
				   markersize=9, lw=0, label='within 2×'),
			Line2D([0], [0], marker='o', color='w', markerfacecolor='#5b9bd5',
				   markersize=9, lw=0, label='2–5×'),
			Line2D([0], [0], marker='o', color='w', markerfacecolor='#bfbfbf',
				   markersize=9, lw=0, label='>5×'),
		]
		ax.legend(handles=legend_elems, loc='lower right', fontsize=10,
				  framealpha=0.95, edgecolor='#cccccc', ncol=2)

		# 9. Inset CDF — cumulative mass vs. fold error
		inset = ax.inset_axes([0.1, 0.58, 0.30, 0.20])
		order = np.argsort(fold_err)
		inset.plot(fold_err[order], np.cumsum(raw[order]) / total_mass * 100,
				   color='#1f4e79', lw=1.5)
		inset.axvline(2, color='#e07b00', ls='--', lw=0.8)
		inset.axvline(5, color='#5555cc', ls=':',  lw=0.8)
		inset.set_xscale('log')
		inset.set_xlim(1, fold_err.max() * 1.1)
		inset.set_ylim(0, 102)
		inset.set_xlabel('Fold error', fontsize=12)
		inset.set_ylabel('Cum. mass (%)', fontsize=12)
		inset.tick_params(labelsize=10)
		inset.grid(True, alpha=0.3, lw=0.4)
		inset.set_title('Mass coverage', fontsize=12, pad=2)

		# Axes labels and title
		ax.set_xlabel(r'Recorded Trade ($\log_{10}$ tonnes)', fontsize=12)
		ax.set_ylabel(r'Modelled Trade ($\log_{10}$ tonnes)', fontsize=12)
		ax.set_title(title, fontsize=14, pad=15)
		ax.grid(alpha=0.2)
		ax.set_axisbelow(True)

		plt.tight_layout()

		if output_dir or filename:
			filename = filename or "weighted_validation.pdf"
			save_path = os.path.join(output_dir if output_dir else os.getcwd(), filename)
			fig.savefig(save_path, dpi=600, bbox_inches='tight')

		return fig, w_r2


	def regional_trade_comparison(
			self, 
			x_log=False, 
			y_log=False, 
			title="Recorded vs Modelled Trade", 
			x_label="Recorded Trade", 
			y_label="Modelled Trade", 
			fontsize=12, 
			xmax=None, 
			ymax=None, 
			rm_outliers=False, 
			ax=None, 
			scatter_color="#1f4e79", 
			point_size=18, 
			point_alpha=0.55,
			show_factor_bands=True,
			factor_bands=(2, 5),
			show_fit_line=False,
			annotate=True,
   			panel_label=None,
			output_dir=None, 
			filename=None):
     
			df = self.val_df
			# Total exports per country-year (including domestic)
			exports_raw = df.groupby(["exp_ISO3", "year"], as_index=False)["raw_tonnes"].sum().rename(columns={"tonnes": "raw_exports"})

			# Total imports per country-year (including domestic)
			imports_raw = df.groupby(["imp_ISO3", "year"], as_index=False)["raw_tonnes"].sum().rename(columns={"tonnes": "raw_imports"})

			exports_pred = df.groupby(["exp_ISO3", "year"], as_index=False)["pred_tonnes"].sum().rename(columns={"tonnes": "pred_exports"})

			# Total imports per country-year (including domestic)
			imports_pred = df.groupby(["imp_ISO3", "year"], as_index=False)["pred_tonnes"].sum().rename(columns={"tonnes": "pred_imports"})

			# Prepare the data
			df_exports = exports_raw.merge(exports_pred, on=["exp_ISO3", "year"])
			df_exports = df_exports.rename(columns={"exp_ISO3": "ISO3"})

			df_imports = imports_raw.merge(imports_pred, on=["imp_ISO3", "year"])
			df_imports = df_imports.rename(columns={"imp_ISO3": "ISO3"})

			# Create a single figure with two panels
			fig, axes = plt.subplots(1, 2, figsize=(14, 7))

			# Exports plot
			df_metrics_ex = self._scatterplot(
			df_exports,
			x_col='raw_tonnes',
			y_col='pred_tonnes',
			x_log=x_log,
			y_log=y_log,
			rm_outliers=rm_outliers,
			title=f"Exports: {title}",
			x_label=x_label,
			y_label=y_label,
			xmax=xmax,
			ymax=ymax,
			fontsize=fontsize,
			scatter_color=scatter_color,
			point_size=point_size,
			point_alpha=point_alpha,
			show_factor_bands=show_factor_bands,
			factor_bands=factor_bands,
			show_fit_line=show_fit_line,
			annotate=annotate,
			panel_label=panel_label,
			ax=axes[0]  # 1st panel
			)

			df_metrics_ex = pd.DataFrame([df_metrics_ex])
			df_metrics_ex['Trade'] = "exports"
			# Imports plot
			df_metrics_im = self._scatterplot(
					df=df_imports,
					x_col="raw_tonnes", y_col="pred_tonnes",
					x_log=x_log, y_log=y_log,
					title=f"Imports: {title}",
					x_label=x_label, y_label=y_label,
					fontsize=fontsize, xmax=xmax, ymax=xmax,
					rm_outliers=rm_outliers,
					scatter_color=scatter_color,
					point_size=point_size,
					point_alpha=point_alpha,
					show_factor_bands=show_factor_bands,
					factor_bands=factor_bands,
					show_fit_line=show_fit_line,
					annotate=annotate,
					panel_label=panel_label,
					ax=axes[1]  # 2nd panel
			)
			df_metrics_im = pd.DataFrame([df_metrics_im])
			df_metrics_im['Trade'] = "imports"
			df_comb = pd.concat([df_metrics_ex, df_metrics_im])
			df_comb["year"] = self.year
			plt.tight_layout()

			# Save combined figure
			if output_dir or filename:
					# Default filename if none provided
					filename = filename or "combined_trade_validation.png"
					
					# Check if the filename includes an extension
					root, ext = os.path.splitext(filename)
					if not ext:
							ext = ".png"  # default to PNG if no extension provided
							filename = root + ext

					# Construct full save path
					save_path = os.path.join(output_dir if output_dir else os.getcwd(), filename)

					# Save the plot with appropriate format
					plt.savefig(save_path, dpi=600, bbox_inches='tight', format=ext.lstrip('.'))
			plt.show()
			plt.close(fig)
			return df_comb

	### Plot map
	# Mass Displacement Plot Function
	def _mass_displacement_plot(self, title="", radius=3, color="darkblue", bins=[0.1, 15, 30, 60, 100, np.inf], labels=['0–15', '15–30', '30–60', '60–100', '>100'], central_longitude=0):
		# Prepare data
		ds = self.mass_displacement()
		lat_vals = ds['lat'].values
		lon_vals = ds['lon'].values
		mass_vals = ds['mass_displacement'].values * 1e-9  # convert to Gt-km

		lat_flat = lat_vals.repeat(len(lon_vals))
		lon_flat = np.tile(lon_vals, len(lat_vals))
		mass_flat = mass_vals.flatten()

		mask = np.isfinite(mass_flat)
		lat_flat = lat_flat[mask]
		lon_flat = lon_flat[mask]
		mass_flat = mass_flat[mask]

		# Define bins and styles
		bins = bins
		labels = labels
		# sizes = [radius**(2*i) for i in range(len(labels))]
		sizes = [radius * (i+1)**3 for i in range(len(labels))]

		colors = [color] * len(labels)  # same border color

		# Assign classes
		class_indices = np.digitize(mass_flat, bins) - 1

		# Plot
		fig = plt.figure(figsize=(12, 8))
		ax = plt.axes(projection=ccrs.Robinson(central_longitude=central_longitude))
		ax.set_global()
		ax.coastlines(resolution='110m', color='gray', linewidth=1)
		ax.add_feature(cfeature.LAND, color='white')
		ax.set_title(title)
		ax.spines['geo'].set_visible(False)

			

		# Plot each class
		for i in range(len(labels)):
			idx = class_indices == i
			if np.any(idx):
				ax.scatter(
					lon_flat[idx], lat_flat[idx],
					s=sizes[i],  # area
					facecolors='none',
					edgecolors=colors[i],
					label=labels[i],
					alpha=0.2 if i == 0 else 1,
					# transform=ccrs.PlateCarree(),
					transform=ccrs.Geodetic(),
					zorder=3
				)

		# Legend and title
		plt.legend(title="Mass Displacement\n(Gt·km)", title_fontsize=14, loc='center left', frameon=False,  bbox_to_anchor=(1, 0.5), fontsize=14)
		plt.title(title, fontsize=18)
		
		return fig, ax

	def _plot_flow_network_gradient(
		self, ax,
		num_edges=None,
		coverage=None,
		edge_alpha=0.6,
		edge_cmap="magma",
		steps=20,
		min_lw=0.1,
		max_lw=2.0,
		lw_scale='log',
		central_longitude=0,
		flow_alpha=False,
		min_alpha=0.05,
		plot_style="bezier",
    	curvature=0.25,
		vmin=None,
		vmax=None,
	):
		from matplotlib.collections import LineCollection

		ds_flow = self._gridded_inflow_outflow()
		flow = ds_flow["flow"].values
		origin_coords = list(zip(ds_flow["origin_lat"].values, ds_flow["origin_lon"].values))
		destination_coords = list(zip(ds_flow["destination_lat"].values, ds_flow["destination_lon"].values))

		flow_clean = np.where(np.isfinite(flow), flow, 0)
		total_flow = flow_clean.sum()
		flat_flow = flow_clean.ravel()
		sorted_indices = np.argsort(flat_flow)[::-1]
		sorted_flows = flat_flow[sorted_indices]

		if (num_edges is None) and (coverage is None):
			raise ValueError("Specify either 'num_edges' or 'coverage' (e.g. coverage=0.9 for top 90% of flow).")
		if (num_edges is not None) and (coverage is not None):
			raise ValueError("Specify only one of 'num_edges' or 'coverage', not both.")

		if num_edges is not None:
			top_indices = sorted_indices[:num_edges]
			top_flows = sorted_flows[:num_edges]
		else:
			cumulative_flow = np.cumsum(sorted_flows)
			threshold_idx = np.searchsorted(cumulative_flow, coverage * total_flow)
			top_indices = sorted_indices[:threshold_idx + 1]
			top_flows = sorted_flows[:threshold_idx + 1]

		coverage_percent = (top_flows.sum() / total_flow) * 100
		print(f"{len(top_flows):,} edges cover {coverage_percent:.2f}% of total flow.")

		out_idxs, in_idxs = np.unravel_index(top_indices, flow.shape)
		flow_vals = flow_clean[out_idxs, in_idxs]

		pos_mask = flow_vals > 0
		if lw_scale == 'log':
			log_vals = np.log1p(flow_vals)
			_vmin = np.log1p(vmin) if vmin is not None else (log_vals[pos_mask].min() if pos_mask.any() else 0.0)
			_vmax = np.log1p(vmax) if vmax is not None else (log_vals[pos_mask].max() if pos_mask.any() else 1.0)
			norm_vals = (log_vals - _vmin) / (_vmax - _vmin + 1e-12)
		else:
			_vmin = vmin if vmin is not None else (flow_vals[pos_mask].min() if pos_mask.any() else 0.0)
			_vmax = vmax if vmax is not None else (flow_vals[pos_mask].max() if pos_mask.any() else 1.0)
			norm_vals = (flow_vals - _vmin) / (_vmax - _vmin + 1e-12)
		norm_vals = np.clip(norm_vals, 0.0, 1.0)   # guard if this panel's own range sits inside the shared window
		widths = min_lw + (max_lw - min_lw) * norm_vals

		cmap_obj = plt.get_cmap(edge_cmap)
		geod = Geod(ellps="WGS84")

		# Normalize longitudes to the visible hemisphere so seam crossings
		# at the back of the globe are detected and dropped below.
		lo = central_longitude - 180.0

		# Pre-compute all geodesic arcs (sorted ascending so heavy flows render on top)
		order = np.argsort(norm_vals)  # lightest first → heaviest last
		arcs = []
		arc_widths = []
		arc_alphas = []
		for idx in order:
			val = flow_vals[idx]
			if val <= 0:
				continue
			out_i, in_j, w, nv = out_idxs[idx], in_idxs[idx], widths[idx], norm_vals[idx]
			lat1, lon1 = origin_coords[out_i]
			lat2, lon2 = destination_coords[in_j]
			# pts = geod.npts(lon1, lat1, lon2, lat2, steps - 2)
			# lons_pts = np.array([lon1] + [p[0] for p in pts] + [lon2])
			# lats_pts = np.array([lat1] + [p[1] for p in pts] + [lat2])
			# lons_pts = lo + (lons_pts - lo) % 360.0
			# arcs.append(np.column_stack([lons_pts, lats_pts]))
			if plot_style == "geodesic":
				pts = geod.npts(
					lon1, lat1,
					lon2, lat2,
					steps - 2
				)

				lons_pts = np.array(
					[lon1] + [p[0] for p in pts] + [lon2]
				)

				lats_pts = np.array(
					[lat1] + [p[1] for p in pts] + [lat2]
				)

				lons_pts = lo + (lons_pts - lo) % 360

				arc = np.column_stack([lons_pts, lats_pts])

			elif plot_style == "straight":

				arc = np.array([
					[lon1, lat1],
					[lon2, lat2]
				])

			elif plot_style == "bezier":

				arc = self._bezier_arc(
					lon1, lat1,
					lon2, lat2,
					curvature=curvature,
					npts=steps
				)

				arc[:, 0] = lo + (arc[:, 0] - lo) % 360

			arcs.append(arc)
			arc_widths.append(w)
			# flow_alpha=True: heavy flows more opaque, light flows more transparent
			arc_alphas.append(min_alpha + (edge_alpha - min_alpha) * nv if flow_alpha else edge_alpha)

		if not arcs:
			return

		arc_widths = np.array(arc_widths)
		arc_alphas = np.array(arc_alphas)

		# Batch render: one LineCollection per gradient colour step.
		# This replaces N_edges × steps individual ax.plot() calls with `steps` calls.
		for k in range(steps - 1):
			frac = k / max(steps - 2, 1)
			r, g, b, _ = cmap_obj(frac)
			segs = []
			seg_widths = []
			seg_colors = []
			for arc, w, a in zip(arcs, arc_widths, arc_alphas):
				# Skip segments that cross the back-of-globe seam
				if abs(arc[k + 1, 0] - arc[k, 0]) > 180:
					continue
				segs.append(arc[k : k + 2])
				seg_widths.append(w)
				seg_colors.append((r, g, b, a))
			if not segs:
				continue
			lc = LineCollection(
				segs,
				colors=seg_colors,
				linewidths=seg_widths,
				transform=ccrs.PlateCarree(),
				zorder=2,
				antialiaseds=False,
			)
			ax.add_collection(lc)

	# Main plotting function
	def plot_network_map(self, title="", radius=3, color="darkblue", bins=[0.1, 15, 30, 60, 100, np.inf], labels=['0–15', '15–30', '30–60', '60–100', '>100'], num_edges=None, coverage=None, edge_alpha=0.6, edge_cmap="magma", steps=20, min_lw=0.1, max_lw=2.0, lw_scale='log', flow_alpha=False, min_alpha=0.05, output_dir=None, filename=None, central_longitude=0, plot_style="bezier", curvature=0.25, vmin=None, vmax=None):
		fig, ax = self._mass_displacement_plot(
			title=title,
			radius=radius,
			color=color,
			bins=bins,
			labels=labels,
			central_longitude=central_longitude,
		)

		self._plot_flow_network_gradient(
			ax=ax,
			num_edges=num_edges,
			coverage=coverage,
			edge_alpha=edge_alpha,
			edge_cmap=edge_cmap,
			steps=steps,
			min_lw=min_lw,
			max_lw=max_lw,
			lw_scale=lw_scale,
			central_longitude=central_longitude,
			flow_alpha=flow_alpha,
			min_alpha=min_alpha,
			plot_style=plot_style,
    		curvature=curvature,
			vmin=vmin, vmax=vmax,
		)

		# Save and show
		plt.tight_layout()
		if output_dir or filename:
			filename = filename or "network_plot.png"
			root, ext = os.path.splitext(filename)
			if not ext:
				ext = ".png"
				filename = root + ext
			save_path = os.path.join(output_dir if output_dir else os.getcwd(), filename)
			fig.savefig(save_path, dpi=600, bbox_inches='tight', format=ext.lstrip('.'))
			print(f"Map saved at: {save_path}")
   
		plt.show()
		plt.close(fig)
	
	# historam 
	def plot_flow_histogram(self, min_flow_threshold=100, figsize=(12, 5)):
		"""
		Nature-style composite plot showing physically meaningful flow distribution
		and mass concentration characteristics.
		
		Parameters
		----------
		min_flow_threshold : float
			Minimum physically meaningful flow in tons (default 0.001 = 1 kg)
		figsize : tuple
			Figure size
		"""
		# Load and prepare data
		ds_flow = self._gridded_inflow_outflow()
		flow = ds_flow["flow"].values
		flow_clean = np.where(np.isfinite(flow), flow, np.nan)
		
		# Flatten and remove NaNs, keep only positive flows
		vals = flow_clean.reshape(-1)
		vals = vals[~np.isnan(vals)]
		vals_pos = vals[vals > 0]
		
		if len(vals_pos) == 0:
			raise ValueError("No positive flow values found.")
		
		# Apply physical threshold - ignore numerically tiny flows
		vals_physical = vals_pos[vals_pos >= min_flow_threshold]
		
		# Calculate mass concentration statistics
		sorted_vals = np.sort(vals_physical)[::-1]  # Largest first
		cumulative_mass = np.cumsum(sorted_vals) / np.sum(sorted_vals)
		
		# Find the 80% mass threshold point
		idx_80 = np.searchsorted(cumulative_mass, 0.8)
		n_connections_80 = idx_80 + 1
		total_connections = len(vals_physical)
		percent_connections = (n_connections_80 / total_connections) * 100
		
		# Create figure
		fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
		
		# Left panel: Flow size distribution (log bins)
		bins = np.logspace(np.log10(vals_physical.min()), 
						np.log10(vals_physical.max()), 50)
		
		counts, _, _ = ax1.hist(vals_physical, bins=bins, 
							color='steelblue', edgecolor='white', 
							alpha=0.8, linewidth=0.5)
		ax1.set_xscale('log')
		ax1.set_xlim(1e-20, None)
		ax1.set_xlabel('Flow Magnitude [tonnes]', fontsize=12, labelpad=10)
		ax1.set_ylabel('Number of Edges', fontsize=12, labelpad=10)
		ax1.set_title('Distribution of Iron Flows', 
					fontsize=13, pad=15)
		ax1.grid(True, alpha=0.3, which='both')
		ax1.tick_params(axis='both', which='major', labelsize=10)
		
		# Add annotation about physical threshold
		# ax1.annotate(f'Physical threshold: {min_flow_threshold} tons\n'
		# 			f'({total_connections:,} total connections)',
		# 			xy=(0.05, 0.95), xycoords='axes fraction',
		# 			bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
		# 			ha='left', va='top', fontsize=9)
		
		# Right panel: Mass concentration (cumulative distribution)
		ax2.plot(range(1, len(cumulative_mass) + 1), cumulative_mass, 
				color='crimson', linewidth=2.5, alpha=0.8)
		ax2.set_xscale('log')
		ax2.set_xlabel('Number of Edges (Ranked by Flow Size)', 
					fontsize=12, labelpad=10)
		ax2.set_ylabel('Cumulative Mass Fraction', fontsize=12, labelpad=10)
		ax2.set_title('Mass Concentration in Global Iron Trade', 
					fontsize=13, pad=15)
		ax2.grid(True, alpha=0.3)
		ax2.set_ylim(0, 1.05)
		ax2.tick_params(axis='both', which='major', labelsize=10)
		
		# Add the 80% mass annotation
		ax2.axhline(y=0.8, color='black', linestyle='--', alpha=0.7, linewidth=1)
		ax2.axvline(x=n_connections_80, color='black', linestyle='--', alpha=0.7, linewidth=1)
		
		ax2.annotate(f'{percent_connections:.1f}% of edges\n'
					f'carry 80% of total mass\n'
					f'({n_connections_80:,} of {total_connections:,} edges)',
					xy=(n_connections_80, 0.8), 
					xytext=(n_connections_80 * 5, 0.5),
					arrowprops=dict(arrowstyle='->', color='black', alpha=0.8,
								connectionstyle="arc3,rad=-0.1"),
					bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
					ha='left', va='center', fontsize=10, fontweight='bold')
		
		# Overall styling
		plt.tight_layout()
		plt.subplots_adjust(top=0.90)
		# fig.suptitle('Global Iron Flow Network Characteristics: Structural Complexity vs. Functional Concentration', 
		# 			fontsize=14, fontweight='bold', y=0.95)
		
		# Print key statistics for manuscript
		print(f"\n=== KEY STATISTICS FOR MANUSCRIPT ===")
		print(f"Total edges analyzed: {len(vals_physical):,}")
		print(f"Flow size range: {vals_physical.min():.2e} to {vals_physical.max():.2e} tons")
		print(f"Edges carrying 80% of mass: {n_connections_80:,} ({percent_connections:.1f}%)")
		print(f"Mass concentration ratio: 1:{total_connections/n_connections_80:.0f}")
		
		return fig, {
			'total_connections': len(vals_physical),
			'connections_80_percent': n_connections_80,
			'percent_connections': percent_connections,
			'mass_concentration_ratio': total_connections / n_connections_80,
			'flow_range': (vals_physical.min(), vals_physical.max())
		}

	@staticmethod
	def overlay_flow_comparison(fn1, fn2, labels=('Extraction→Production', 'Production→In-use'),
								 colors=('steelblue', 'coral'), figsize=(12, 5)):
		"""
		Overlay two FlowNetworks' edge-weight distributions and mass
		concentration (rank-ordered cumulative mass vs. edge count).

		fn1, fn2 : FlowNetwork
			Two already-built networks (flow already computed via
			balance_kernel_to_marginals / ipf_flows) to compare, e.g. two
			stages of a supply chain.
		"""
		fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

		all_vals = []
		for fn in (fn1, fn2):
			ds_flow = fn._gridded_inflow_outflow()
			flow = ds_flow["flow"].values
			flow_clean = np.where(np.isfinite(flow), flow, np.nan)
			vals = flow_clean.reshape(-1)
			vals = vals[~np.isnan(vals)]
			all_vals.append(vals[vals > 0])

		global_min = min(v.min() for v in all_vals)
		global_max = max(v.max() for v in all_vals)
		bins = np.logspace(np.log10(global_min), np.log10(global_max), 50)

		for i, (vals_pos, label, color) in enumerate(zip(all_vals, labels, colors)):
			sorted_vals = np.sort(vals_pos)[::-1]
			cumulative_mass = np.cumsum(sorted_vals) / np.sum(sorted_vals)

			idx_80 = np.searchsorted(cumulative_mass, 0.8)
			n_edges_80 = idx_80 + 1
			total_edges = len(vals_pos)
			percent_edges = (n_edges_80 / total_edges) * 100

			# Percent of THIS network's own edges per bin — comparable shape
			# regardless of total edge count, and readable units (no "density").
			weights = np.full(vals_pos.shape, 100.0 / total_edges)
			ax1.hist(vals_pos, bins=bins, weights=weights, color=color,
					  histtype='step', linewidth=2, label=label)

			ax2.semilogx(range(1, len(cumulative_mass) + 1), cumulative_mass,
						color=color, linewidth=2.5, alpha=0.8, label=label)
			ax2.axhline(y=0.8, color=color, linestyle='--', alpha=0.5, linewidth=1)
			ax2.axvline(x=n_edges_80, color=color, linestyle='--', alpha=0.5, linewidth=1)

			y_text = 0.9 if i == 0 else 0.6
			x_frac = 0.05 if i == 0 else 0.02
			ax2.annotate(f'{label}\n{percent_edges:.1f}% of edges\ncarry 80% of mass',
						xy=(n_edges_80, 0.8),
						xytext=(n_edges_80 * x_frac, y_text),
						arrowprops=dict(arrowstyle='->', color=color, alpha=0.7),
						bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.8),
						ha='right', va='center', fontsize=12)

		ax1.set_xscale('log')
		ax1.tick_params(axis='both', labelsize=14)
		ax1.set_xlabel('Flow Magnitude [tonnes]', fontsize=14)
		ax1.set_ylabel('% of edges', fontsize=14)
		ax1.set_title('Distribution of Iron Flows', fontsize=16)
		ax1.legend()

		ax2.tick_params(axis='both', labelsize=14)
		ax2.set_xlabel('Number of Edges (Ranked by Flow Size)', fontsize=14)
		ax2.set_ylabel('Cumulative Mass Fraction', fontsize=14)
		ax2.set_title('Mass Concentration in Global Iron Trade', fontsize=16)
		ax2.set_ylim(0, 1.05)

		plt.tight_layout()
		plt.show()
		return fig

	@staticmethod
	def flow_metrics(
		val_df,
		raw_col="raw_tonnes",
		pred_col="pred_tonnes",
		label=None,
		factors=(2, 5, 10),
	):
		"""Unweighted and mass-weighted agreement statistics for a matched
		recorded-vs-modelled bilateral frame.

		Pairs with a zero or non-finite value on either side are dropped, since
		the statistics are computed in log space. The number dropped is reported
		so the exclusion is visible rather than silent.
		"""
		d = val_df[[raw_col, pred_col]].apply(pd.to_numeric, errors="coerce")
		n_input = len(d)

		keep = np.isfinite(d[raw_col]) & np.isfinite(d[pred_col]) \
			& (d[raw_col] > 0) & (d[pred_col] > 0)
		d = d[keep]
		n = len(d)
		if n == 0:
			raise ValueError("No usable pairs after dropping zero/non-finite values.")

		y_true = d[raw_col].to_numpy(dtype=float)
		y_pred = d[pred_col].to_numpy(dtype=float)

		log_err = np.log10(y_pred) - np.log10(y_true)
		abs_log_err = np.abs(log_err)

		w = y_true / y_true.sum()

		out = {
			"label": label,
			"n_pairs_input": n_input,
			"n_pairs_used": n,
			"n_pairs_dropped": n_input - n,
			"recorded_Gt": y_true.sum() * 1e-9,
			"modelled_Gt": y_pred.sum() * 1e-9,
			"total_mass_ratio": y_pred.sum() / y_true.sum(),
		}

		for f in factors:
			hit = abs_log_err <= np.log10(f)
			out[f"within_{f}x_unweighted"] = float(hit.mean())
			out[f"within_{f}x_massweighted"] = float(w[hit].sum())

		# log-space fit
		out["R2_loglog"] = float(np.corrcoef(np.log10(y_true), np.log10(y_pred))[0, 1] ** 2)
		out["RMSLE"] = float(np.sqrt(np.mean(log_err ** 2)))
		out["MALE"] = float(np.mean(abs_log_err))
		out["MedALE"] = float(np.median(abs_log_err))
		out["bias_log10"] = float(np.mean(log_err))

		# mass-weighted log-space error: the honest weighted analogue of MALE
		out["MALE_massweighted"] = float(np.sum(w * abs_log_err))

		# level-space weighted R2, reproducing validate_group_baci exactly
		y_bar = np.average(y_true, weights=w)
		denom = np.sum(w * (y_true - y_bar) ** 2)
		out["mass_weighted_R2"] = float(
			1.0 - np.sum(w * (y_true - y_pred) ** 2) / denom
		) if denom > 0 else np.nan

		return out

	@staticmethod
	def weighted_r2_diagnostics(
		val_df,
		raw_col="raw_tonnes",
		pred_col="pred_tonnes",
		top=10,
	):
		"""Show which corridors drive the level-space mass-weighted R2.

		The metric is 1 - sum(w*(y-yhat)^2) / sum(w*(y-ybar)^2) with w proportional
		to y. Both sums are cubic in the largest flow, so a handful of corridors
		determine the result almost entirely. When the same model scores 0.83 on
		one stage and 0.13 on another, the explanation is usually one or two large
		pairs, not a systematic difference in skill. This function names them.
		"""
		d = val_df.copy()
		for c in (raw_col, pred_col):
			d[c] = pd.to_numeric(d[c], errors="coerce")
		d = d[np.isfinite(d[raw_col]) & np.isfinite(d[pred_col])]
		d = d[(d[raw_col] > 0) & (d[pred_col] > 0)]

		y = d[raw_col].to_numpy(dtype=float)
		yh = d[pred_col].to_numpy(dtype=float)
		w = y / y.sum()
		ybar = np.average(y, weights=w)

		d = d.assign(
			weight=w,
			sse_contrib=w * (y - yh) ** 2,
			sst_contrib=w * (y - ybar) ** 2,
			fold_error=yh / y,
		)
		d["sse_share"] = d["sse_contrib"] / d["sse_contrib"].sum()

		cols = [c for c in ("exp_ISO3", "imp_ISO3") if c in d.columns]
		cols += [raw_col, pred_col, "fold_error", "weight", "sse_share"]

		return d.sort_values("sse_contrib", ascending=False).head(top)[cols]

	@staticmethod
	def compare_specifications(metric_dicts):
		"""Stack the output of flow_metrics across model variants into one table."""
		df = pd.DataFrame(metric_dicts)
		front = ["label", "n_pairs_used",
				 "within_2x_massweighted", "within_2x_unweighted",
				 "within_5x_massweighted", "within_5x_unweighted",
				 "R2_loglog", "mass_weighted_R2", "MALE", "MALE_massweighted"]
		cols = [c for c in front if c in df.columns] + \
			   [c for c in df.columns if c not in front]
		return df[cols]

	@classmethod
	def run_spec_comparison(
		cls,
		grid_path,
		json_path,
		cfg,
		train_years,
		test_year,
		fit_time=None,
		distance_source="grid",
		distance_col="dist_km_geo",   # which cfg["controls"] column feeds fit_country_ppml_train; also used to build the distance_source="country" fallback frame
		dyadic_terms=("contig", "comlang_off", "pta"),
		min_flow=10.0,
		balance_max_iters=500,
		balance_tol=1e-6,
		verbose=False,
	):
		"""
		Compare M0-M4 gravity-model specifications for a single stage.
		Domestic pairs are kept in every spec (drop_domestic=False) -- domestic
		prediction is a project goal, so no spec here extrapolates a
		cross-border-only fit onto domestic flows (see the removed M5,
		"domestic dropped": useful as a one-off elasticity-sensitivity check,
		not as a candidate for the reported/production model):

		  M0  null kernel + IPF        K = 1. Marginals only, no gravity term.
		                               THE BENCHMARK. Everything else must beat it.
		  M1  naive gravity + IPF      Distance-only gravity, no fixed effects.
		  M2  PPML+FE, no IPF          Gravity alone, marginals not enforced.
		  M3  PPML + IPF               The reported model: kernel = distance +
		                               tariff only (include_fixed_effects=False).
		  M4  M3 + dyadic controls     dyadic_terms, e.g. contig, comlang_off, pta.

		Why M3's kernel omits the fitted exporter/importer FE even though the
		regression always estimates them: FE are essential IN THE REGRESSION
		to avoid omitted-variable bias in beta_d/beta_t (drop them there and
		the distance coefficient's sign flips -- see fit_country_ppml_train's
		use_exporter_fe/use_importer_fe). But once IPF/balance_kernel_to_
		marginals runs, they add nothing: FE are a pure per-row (exporter) x
		per-column (importer) multiplicative constant on the kernel, and IPF
		is mathematically invariant to any such rescaling applied beforehand
		-- it converges to the exact same balanced matrix regardless, since
		pre-multiplying by row/column constants doesn't change the kernel's
		scaling-equivalence class. (An earlier version of this method tested
		an M3b with include_fixed_effects=True to confirm this empirically:
		bit-for-bit identical to M3 on every metric, as the math predicts --
		removed rather than kept as a permanently-redundant comparison.) FE
		could only show up as a real difference for a spec that skips IPF --
		M2 is the candidate for that, but note M2 currently shares kern_kw
		with M3/M4 (include_fixed_effects=False), so as configured it isn't
		actually testing that distinction either.

		M0 vs M3 answers whether the gravity specification predicts trade
		volumes at all, or only their distribution conditional on known
		totals. M2 vs M3 shows what enforcing the IPF marginal constraint
		costs and buys.

		Uses this class's own flow_metrics/compare_specifications/
		weighted_r2_diagnostics static methods.

		Parameters
		----------
		grid_path : str or xr.Dataset
			Passed to FlowNetwork(...) for every instance built during the run.
		json_path : str
			Path to grouped_region.json (ISO3 -> grouped-region label).
		cfg : dict
			Stage config with keys: src, snk, train_csv, val_csv, controls
			(outflow/inflow var names, training/validation bilateral CSVs,
			and the gravity controls CSV for this stage).
		train_years : list of int
		test_year : int
		fit_time : str or None
			time= value used to construct the training FlowNetwork instance.
			Defaults to f"{train_years[0]}-01-01".
		distance_source : "grid" or "country"
			Passed to build_grid_kernel_from_ppml.
		dyadic_terms : sequence of str
			Extra bilateral controls used for M4 (must exist in cfg["controls"]).
		min_flow : float
			Passed to truncate_flow.
		balance_max_iters, balance_tol : IPF/truncation settings.
		verbose : bool

		Returns
		-------
		table : pd.DataFrame
			One row per spec (M0-M4) from compare_specifications.
		coefs : pd.DataFrame
			Fitted PPML coefficients for the base/dyadic fits.
		frames : dict[str, pd.DataFrame]
			Per-spec bilateral validation dataframes, keyed "M0".."M4".
		"""
		fit_time = fit_time or f"{train_years[0]}-01-01"
		dyadic_terms = list(dyadic_terms)

		def _dist_frame():
			# Only actually consulted when distance_source="country" (build_grid_
			# kernel_from_ppml ignores country_distance_df under "grid"); reads
			# whichever column distance_col names -- e.g. "distw" for a raw CEPII
			# column, "dist_km_geo"/"dist_km_gdp", kept under its own name (no
			# rename) and looked up via country_distance_col in kern_kw below,
			# so the country-mode kernel reads the exact same column training used.
			return (pd.read_csv(cfg["controls"])[["exp_ISO3", "imp_ISO3", distance_col]]
					.drop_duplicates(["exp_ISO3", "imp_ISO3"])
					.assign(year=test_year))

		def _new(train_result=None):
			fn = cls(grid_path, cfg["src"], cfg["snk"], time=test_year)
			if train_result is not None:
				fn.country_ppml_results, fn.country_ppml_params = train_result
			return fn

		def _validate(fn, label):
			fn.bilateral_flow(test_year, json_path)
			df, _ = fn.validate_bilateral(
				bilateral_csv_path=cfg["val_csv"], year=test_year,
				column="tonnes", x_log=True, y_log=True, annotate=False,
				plot=False,   # run_spec_comparison calls this once per spec (M0-M4) x 2 stages -- don't pop up a scatter plot each time
			)
			return cls.flow_metrics(df, label=label), df

		rows, frames = [], {}
		dist_df = _dist_frame()

		# ── fits ─────────────────────────────────────────────────────────────
		fn_fit = cls(grid_path, cfg["src"], cfg["snk"], time=fit_time)

		base = fn_fit.fit_country_ppml_train(
			bilateral_csv_path=cfg["train_csv"], train_years=train_years,
			controls_csv_path=cfg["controls"], flow_col="tonnes",
			distance_col=distance_col,
			drop_domestic=False, verbose=verbose)

		dyad = fn_fit.fit_country_ppml_train(
			bilateral_csv_path=cfg["train_csv"], train_years=train_years,
			controls_csv_path=cfg["controls"], flow_col="tonnes",
			distance_col=distance_col,
			extra_bilateral_terms=dyadic_terms,
			drop_domestic=False, verbose=verbose)

		coefs = pd.DataFrame([
			dict(spec="PPML+FE",              **{k: base[1][k] for k in ("distance_coef", "tariff_coef", "n_obs")}),
			dict(spec="PPML+FE+dyadic",       **{k: dyad[1][k] for k in ("distance_coef", "tariff_coef", "n_obs")}),
		])
		for extra in dyadic_terms:
			coefs[extra] = [dyad[1]["all_params"].get(extra, np.nan) if s == "PPML+FE+dyadic" else np.nan
							for s in coefs["spec"]]

		kern_kw = dict(
			year=test_year, include_fixed_effects=False,
			country_to_grouped_region=json_path,
			distance_source=distance_source, country_distance_df=dist_df,
			country_distance_col=distance_col,
			trade_tariff_path=cfg["controls"],
			exporter_col="exp_ISO3", importer_col="imp_ISO3", tariff_col="tariff",
		)

		# ── M0: null kernel + IPF ───────────────────────────────────────────
		fn = _new()
		ones = np.ones((len(fn.out_coords), len(fn.in_coords)))
		fn.balance_kernel_to_marginals(kernel=ones, max_iters=balance_max_iters, tol=balance_tol)
		fn.truncate_flow(min_flow=min_flow, max_iters=balance_max_iters)
		m, d = _validate(fn, "M0 null kernel + IPF")
		rows.append(m); frames["M0"] = d

		# ── M1: naive gravity + IPF (old specification) ─────────────────────
		fn = _new()
		fn.gravity_model(distance="pairwise_haversine", year=test_year,
						 trade_tariff_path=cfg["controls"])
		fn.ipf_flows(max_iters=balance_max_iters, tol=balance_tol)
		fn.truncate_flow(min_flow=min_flow, max_iters=balance_max_iters)
		m, d = _validate(fn, "M1 naive gravity + IPF")
		rows.append(m); frames["M1"] = d

		# ── M2: PPML+FE, no IPF ──────────────────────────────────────────────
		fn = _new(base)
		k = fn.build_grid_kernel_from_ppml(**kern_kw)
		fn.predict_flows_no_ipf(kernel=k, scale_to_total=True)
		m, d = _validate(fn, "M2 PPML+FE, no IPF")
		rows.append(m); frames["M2"] = d

		# ── M3: PPML+FE + IPF ─────────────────────────────────────────────────
		fn = _new(base)
		k = fn.build_grid_kernel_from_ppml(**kern_kw)
		fn.balance_kernel_to_marginals(kernel=k, max_iters=balance_max_iters, tol=balance_tol)
		fn.truncate_flow(min_flow=min_flow, max_iters=balance_max_iters)
		m, d = _validate(fn, "M3 PPML + IPF")
		rows.append(m); frames["M3"] = d

		# ── M4: + dyadic controls ────────────────────────────────────────────
		fn = _new(dyad)
		k = fn.build_grid_kernel_from_ppml(
			**kern_kw, extra_bilateral_terms=dyadic_terms,
			bilateral_controls_path=cfg["controls"])
		fn.balance_kernel_to_marginals(kernel=k, max_iters=balance_max_iters, tol=balance_tol)
		fn.truncate_flow(min_flow=min_flow, max_iters=balance_max_iters)
		m, d = _validate(fn, "M4 + dyadic controls")
		rows.append(m); frames["M4"] = d

		table = cls.compare_specifications(rows)

		if verbose:
			print("\nCoefficients:\n", coefs.to_string(index=False))
			print("\nValidation:\n", table.to_string(index=False))
			print("\nCorridors driving weighted R2 in the reported model:")
			print(cls.weighted_r2_diagnostics(frames["M3"], top=10).to_string(index=False))

		return table, coefs, frames

	def __str__(self):
		lines = []
		lines.append("🌍 Grid Dataset Summary")
		lines.append(f"  NetCDF Source: {getattr(self, 'source_file', 'unknown')}")
		lines.append(f"  Time Selected: {getattr(self, 'selected_time', 'N/A')}")
		lines.append(f"  Inflow Var: {self.inflow_var} ({self.ds[self.inflow_var].attrs['units']})")
		lines.append(f"  Outflow Var: {self.outflow_var} ({self.ds[self.inflow_var].attrs['units']})")
		lines.append(f"  Total Flow (IO): {self.ds[self.outflow_var].sum().item():,.2f} {self.ds[self.outflow_var].sum().item():,.2f}")

		if hasattr(self, "ensemble") and isinstance(self.ensemble, np.ndarray):
			lines.append("\n📊 Ensemble Graph")
			lines.append(f"  Shape: {self.ensemble.shape}")
			lines.append(f"  Total Weight: {self.ensemble.sum():,.2f}")
			lines.append(f"  Nonzero Edges: {(self.ensemble > 0).sum()}")

		if hasattr(self, "flow") and isinstance(self.flow, np.ndarray):
			lines.append("\n📦 Flow Graph")
			lines.append(f"  Shape: {self.flow.shape}")
			lines.append(f"  Total Flow: {self.flow.sum():,.2f}")
			lines.append(f"  Nonzero Edges: {(self.flow > 0).sum()}")

		return "\n".join(lines)
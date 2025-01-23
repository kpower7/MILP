import os
import pandas as pd
import numpy as np
from pulp import *
from sklearn.linear_model import LinearRegression
from math import radians, sin, cos, sqrt, atan2
from tqdm import tqdm
import gc
import psutil
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

#%% Configuration and Constants
# Constants
DATA_PATH = r'C:\Users\k_pow\OneDrive\Documents\MIT\MITx SCM\IAP 2025\SCM275x\Assignment Files\Data'
PALLET_SPACE_SQFT = 25  # Square feet per pallet position (including aisles and maneuvering)
PALLET_PROCESS_TIME = 0.5  # 30 minutes for inbound and outbound processing
WORK_HOURS_PER_DAY = 8
WORK_DAYS_PER_MONTH = 22
EFFICIENCY_FACTOR = 0.85  # Workers effective time is 85% of work hours
PALLETS_PER_TRUCK = 26
M = 1000000  # Big-M constant for binary constraints

# Performance Configuration
BATCH_SIZE = 1000  # Number of records to process at once
MAX_WORKERS = 4  # Maximum number of parallel workers
MEMORY_THRESHOLD = 90  # Increased from 85%

# Output configuration
DETAILED_OUTPUT = True
LOG_FILE = "optimization_log.txt"

#%% Helper Functions
def log_message(message, print_to_console=True):
    """Log message to file and optionally print to console"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] {message}"
    
    with open(LOG_FILE, "a") as f:
        f.write(log_entry + "\n")
    
    if print_to_console:
        print(message)

def check_memory_usage():
    """Check current memory usage and trigger garbage collection if needed"""
    memory = psutil.Process().memory_percent()
    if memory > MEMORY_THRESHOLD:
        log_message(f"Memory usage high ({memory:.1f}%). Triggering garbage collection...")
        gc.collect()
        return True
    return False

def safe_read_csv(filepath, chunksize=None):
    """Safely read a CSV file with error handling and optional chunking"""
    try:
        if chunksize:
            return pd.read_csv(filepath, chunksize=chunksize)
        return pd.read_csv(filepath)
    except Exception as e:
        log_message(f"Error reading {filepath}: {str(e)}")
        return None

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate the great circle distance between two points on Earth"""
    R = 3959.87433  # Earth's radius in miles

    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    distance = R * c

    return distance

def process_dataframe_in_batches(df, batch_size, processing_func, desc="Processing"):
    """Process a dataframe in batches with progress tracking"""
    results = []
    total_batches = len(df) // batch_size + (1 if len(df) % batch_size else 0)
    
    with tqdm(total=total_batches, desc=desc) as pbar:
        for i in range(0, len(df), batch_size):
            batch = df.iloc[i:i + batch_size]
            result = processing_func(batch)
            results.append(result)
            check_memory_usage()
            pbar.update(1)
    
    return pd.concat(results) if isinstance(results[0], pd.DataFrame) else results

def create_location_coordinate_map(stores_df):
    """Create an efficient mapping of locations to coordinates"""
    location_coords = {}
    for _, store in stores_df.iterrows():
        location_key = f"{store['City'].strip()},{store['State'].strip()}"
        location_coords[location_key] = {
            'Latitude': store['Latitude'],
            'Longitude': store['Longitude']
        }
    return location_coords

def process_rate_batch(batch_data):
    """Process a batch of rates for the rate model"""
    origins = []
    destinations = []
    costs = []
    warnings = []
    
    for _, row in batch_data.iterrows():
        try:
            # Parse origin and destination with state
            origin_parts = row['Origin'].strip().split(',')
            dest_parts = row['Destination'].strip().split(',')
            
            if len(origin_parts) != 2 or len(dest_parts) != 2:
                warnings.append(f"Invalid location format: {row['Origin']} to {row['Destination']}")
                continue
            
            origins.append(origin_parts)
            destinations.append(dest_parts)
            costs.append(row['Cost_FTL'])
            
        except Exception as e:
            warnings.append(f"Error processing rate: {str(e)}")
    
    return origins, destinations, costs, warnings

def create_rate_model(rates_df, stores_df):
    """Create a regression model for transportation rates with batch processing"""
    log_message("Creating rate model...")
    
    # Create a mapping of city,state to coordinates
    coord_map = create_location_coordinate_map(stores_df)
    log_message(f"Created coordinate map for {len(coord_map)} locations")
    
    # Process rates in batches
    distances = []
    valid_costs = []
    warnings = []
    
    def process_rate(row):
        try:
            origin_parts = row['Origin'].strip().split(',')
            dest_parts = row['Destination'].strip().split(',')
            
            if len(origin_parts) != 2 or len(dest_parts) != 2:
                warnings.append(f"Invalid location format: {row['Origin']} to {row['Destination']}")
                return None
            
            origin_key = f"{origin_parts[0].strip()},{origin_parts[1].strip()}"
            dest_key = f"{dest_parts[0].strip()},{dest_parts[1].strip()}"
            
            if origin_key not in coord_map or dest_key not in coord_map:
                warnings.append(f"Location not found: {origin_key} or {dest_key}")
                return None
            
            origin_coords = coord_map[origin_key]
            dest_coords = coord_map[dest_key]
            
            distance = haversine_distance(
                origin_coords['Latitude'], origin_coords['Longitude'],
                dest_coords['Latitude'], dest_coords['Longitude']
            )
            
            return (distance, row['Cost_FTL'])
            
        except Exception as e:
            warnings.append(f"Error processing rate: {str(e)}")
            return None
    
    for _, batch in rates_df.groupby(np.arange(len(rates_df)) // BATCH_SIZE):
        results = [process_rate(row) for _, row in batch.iterrows()]
        valid_results = [r for r in results if r is not None]
        
        if valid_results:
            batch_distances, batch_costs = zip(*valid_results)
            distances.extend(batch_distances)
            valid_costs.extend(batch_costs)
        
        check_memory_usage()
    
    if len(warnings) > 0:
        log_message(f"\nFound {len(warnings)} warnings while processing rates:")
        for warning in warnings[:10]:
            log_message(warning)
        if len(warnings) > 10:
            log_message(f"... and {len(warnings)-10} more warnings")
    
    if not distances:
        log_message("Warning: No valid rates found. Using simple distance-based model.")
        # Create a more reasonable fallback model
        model = LinearRegression()
        model.coef_ = np.array([1.5])  # Reduced from 2.5
        model.intercept_ = 300.0  # Reduced from 500
        return model
    
    # Calculate distances and create model
    distances = np.array(distances).reshape(-1, 1)
    valid_costs = np.array(valid_costs)
    
    # Create and fit the model
    model = LinearRegression()
    model.fit(distances, valid_costs)
    
    log_message(f"Rate model created with coefficients:")
    log_message(f"- Cost per mile: ${model.coef_[0]:.2f}")
    log_message(f"- Base cost: ${model.intercept_:.2f}")
    
    return model

def create_transportation_matrix(facilities_df, stores_df, rate_model):
    """Create matrix of transportation rates between facilities and stores with batch processing"""
    log_message("Creating transportation matrix...")
    
    # Pre-calculate store coordinates
    store_coords = {
        store['StoreID']: (store['Latitude'], store['Longitude'])
        for _, store in stores_df.iterrows()
    }
    
    # Create facility coordinates mapping with fallback options
    facility_coords = {}
    warnings = []
    
    for _, facility in facilities_df.iterrows():
        try:
            city, state = [part.strip() for part in facility['Location'].split(',')]
            
            # Try exact city match
            facility_loc = stores_df[
                (stores_df['City'].str.strip() == city) & 
                (stores_df['State'].str.strip() == state)
            ]
            
            if not facility_loc.empty:
                coords = facility_loc.iloc[0]
                facility_coords[facility['FacilityID']] = (coords['Latitude'], coords['Longitude'])
            else:
                # Try state average
                state_stores = stores_df[stores_df['State'].str.strip() == state]
                if not state_stores.empty:
                    avg_lat = state_stores['Latitude'].mean()
                    avg_lon = state_stores['Longitude'].mean()
                    facility_coords[facility['FacilityID']] = (avg_lat, avg_lon)
                    warnings.append(f"Using state average coordinates for {facility['FacilityID']}")
                else:
                    # Fallback to US center
                    facility_coords[facility['FacilityID']] = (39.8283, -98.5795)
                    warnings.append(f"Using US center coordinates for {facility['FacilityID']}")
                    
        except Exception as e:
            facility_coords[facility['FacilityID']] = (39.8283, -98.5795)
            warnings.append(f"Error processing facility {facility['FacilityID']}: {str(e)}")
    
    # Log warnings
    if warnings:
        log_message("\nWarnings during facility coordinate mapping:")
        for warning in warnings[:10]:
            log_message(warning)
        if len(warnings) > 10:
            log_message(f"... and {len(warnings) - 10} more warnings")
    
    # Calculate rates in parallel
    rates = {}
    
    def calculate_facility_rates(facility_id):
        facility_rates = {}
        fac_lat, fac_lon = facility_coords[facility_id]
        
        for store_id, (store_lat, store_lon) in store_coords.items():
            try:
                distance = haversine_distance(fac_lat, fac_lon, store_lat, store_lon)
                rate = rate_model.predict([[distance]])[0]
                facility_rates[(facility_id, store_id)] = rate
            except Exception as e:
                log_message(f"Error calculating rate for {facility_id} to {store_id}: {str(e)}")
                facility_rates[(facility_id, store_id)] = distance * 1.5 + 300
        
        return facility_rates
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_facility = {
            executor.submit(calculate_facility_rates, f_id): f_id 
            for f_id in facilities_df['FacilityID']
        }
        
        with tqdm(total=len(future_to_facility), desc="Calculating rates") as pbar:
            for future in as_completed(future_to_facility):
                facility_rates = future.result()
                rates.update(facility_rates)
                pbar.update(1)
                check_memory_usage()
    
    log_message(f"Created transportation rates for {len(rates)} facility-store pairs")
    return rates

def process_demand_batch(batch_df):
    """Process a batch of demand records"""
    return batch_df.groupby(['StoreID', 'SKU', 'month'])['Demand'].sum().reset_index()

def aggregate_demand(demand_df, level='monthly'):
    """Aggregate demand based on specified level with batch processing"""
    log_message("Aggregating demand by product family...")
    
    if level != 'monthly':
        raise ValueError(f"Unsupported aggregation level: {level}")
    
    # Ensure month is numeric
    if demand_df['month'].dtype == object:
        month_map = {
            'January': 1, 'February': 2, 'March': 3, 'April': 4,
            'May': 5, 'June': 6, 'July': 7, 'August': 8,
            'September': 9, 'October': 10, 'November': 11, 'December': 12
        }
        demand_df['month'] = demand_df['month'].map(month_map)
    
    # Load products data for family mapping
    products_df = safe_read_csv(os.path.join(DATA_PATH, 'products.csv'))
    if products_df is None:
        raise Exception("Failed to load products.csv")
    
    # Create SKU to family mapping
    sku_to_family = dict(zip(products_df['SKU'], products_df['Product Family']))
    
    # Add product family column
    demand_df['Product_Family'] = demand_df['SKU'].map(sku_to_family)
    
    # Aggregate demand by store, product family, and month
    aggregated = demand_df.groupby(['StoreID', 'Product_Family', 'month'])['Demand'].sum().reset_index()
    
    # Rename Product_Family to SKU for compatibility with existing code
    aggregated = aggregated.rename(columns={'Product_Family': 'SKU'})
    
    log_message(f"Aggregated {len(demand_df)} records into {len(aggregated)} unique combinations")
    log_message(f"Reduced from {len(demand_df['SKU'].unique())} SKUs to {len(aggregated['SKU'].unique())} product families")
    
    return aggregated

def select_facilities(facilities_df, mode='all', criteria=None):
    """Select facilities based on specified mode and criteria"""
    log_message(f"Selecting facilities using mode: {mode}")
    
    if mode == 'baseline':
        selected = facilities_df[facilities_df['Current'] == 1].copy()
        log_message(f"Selected {len(selected)} current facilities")
        
    elif mode == 'all':
        selected = facilities_df.copy()
        log_message(f"Selected all {len(selected)} facilities")
        
    elif mode == 'optimal':
        # No size or cost restrictions - use all facilities
        selected = facilities_df.copy()
        
        if criteria and criteria.get('states'):
            mask = facilities_df['Location'].str.split(',').str[1].str.strip().isin(criteria['states'])
            selected = facilities_df[mask].copy()
            
        log_message(f"Selected {len(selected)} facilities")
            
    else:
        raise ValueError(f"Unsupported facility selection mode: {mode}")
    
    if len(selected) == 0:
        log_message("Warning: No facilities selected! Check selection criteria.")
        return None
    
    # Calculate facility costs
    selected['Monthly_Cost'] = selected['Size_SqFt'] * (
        selected['RentCost_SqFt'] + 
        selected['UtilitiesOpsCost_SqFt']
    )
    
    # Add some useful metrics
    selected['Cost_per_SqFt'] = selected['Monthly_Cost'] / selected['Size_SqFt']
    selected['Pallet_Capacity'] = (selected['Size_SqFt'] / PALLET_SPACE_SQFT).astype(int)
    
    log_message("\nSelected Facility Statistics:")
    log_message(f"- Total Capacity: {selected['Pallet_Capacity'].sum():,} pallets")
    log_message(f"- Average Cost/SqFt: ${selected['Cost_per_SqFt'].mean():.2f}")
    log_message(f"- Total Monthly Cost: ${selected['Monthly_Cost'].sum():,.2f}")
    
    return selected

def create_optimization_model(facilities_df, demand_df, transportation_rates, labor_cost_df):
    """Create the supply chain optimization model using PuLP with memory optimization"""
    log_message("\nCreating optimization model...")
    start_time = time.time()
    
    model = LpProblem("Supply Chain Optimization", LpMinimize)
    
    # Extract sets
    facilities = facilities_df['FacilityID'].tolist()
    stores = demand_df['StoreID'].unique().tolist()
    products = demand_df['SKU'].unique().tolist()  # Now these are product families
    months = range(1, 13)
    
    log_message(f"Problem dimensions:")
    log_message(f"- Facilities: {len(facilities)}")
    log_message(f"- Stores: {len(stores)}")
    log_message(f"- Product Families: {len(products)}")
    log_message(f"- Months: {len(list(months))}")
    
    # Calculate expected model size
    num_ship_vars = len(facilities) * len(stores) * len(products) * len(list(months))
    num_facility_vars = len(facilities)
    num_worker_vars = len(facilities) * len(list(months))
    num_binary_vars = len(facilities) * len(stores) * len(list(months))
    
    total_vars = num_ship_vars + num_facility_vars + num_worker_vars + num_binary_vars
    log_message(f"\nExpected model size:")
    log_message(f"- Shipping variables: {num_ship_vars:,}")
    log_message(f"- Facility variables: {num_facility_vars:,}")
    log_message(f"- Worker variables: {num_worker_vars:,}")
    log_message(f"- Binary variables: {num_binary_vars:,}")
    log_message(f"- Total variables: {total_vars:,}")
    
    # Create variables in batches to manage memory
    log_message("\nCreating decision variables...")
    
    # Main shipping variables
    ship = {}
    batch_size = min(BATCH_SIZE, len(facilities))
    with tqdm(total=len(facilities), desc="Creating shipping variables") as pbar:
        for i in range(0, len(facilities), batch_size):
            batch_facilities = facilities[i:i + batch_size]
            for f in batch_facilities:
                for s in stores:
                    for p in products:
                        for m in months:
                            ship[f,s,p,m] = LpVariable(f"ship_{f}_{s}_{p}_{m}", 
                                                     lowBound=0, cat='Integer')
            pbar.update(len(batch_facilities))
            check_memory_usage()
    
    # Facility variables
    use_facility = LpVariable.dicts("use_facility", facilities, cat='Binary')
    model.use_facility = use_facility  # Store for access after optimization
    
    # Worker variables
    workers = LpVariable.dicts("workers",
                             ((f,m) for f in facilities for m in months),
                             lowBound=0, cat='Integer')
    
    # Binary indicators for monthly deliveries
    ship_binary = LpVariable.dicts("ship_binary",
                                 ((f,s,m) for f in facilities 
                                  for s in stores for m in months),
                                 cat='Binary')
    
    log_message("Variables created")
    
    # Objective Function
    log_message("\nSetting objective function...")
    model += (
        # Facility costs (paid in full regardless of utilization)
        lpSum(use_facility[f] * facilities_df.loc[facilities_df['FacilityID'] == f, 'Monthly_Cost'].iloc[0] 
              for f in facilities) +
        # Transportation costs
        lpSum(ship[f,s,p,m] * transportation_rates.get((f,s), 0) / PALLETS_PER_TRUCK
             for f in facilities for s in stores 
             for p in products for m in months) +
        # Labor costs
        lpSum(workers[f,m] * labor_cost_df.loc[
            labor_cost_df['Location'].str.contains(
                facilities_df.loc[facilities_df['FacilityID'] == f, 'Location'].iloc[0].split(',')[0]
            ), 'Local Labor Cost (USD/hour)'
        ].iloc[0] * WORK_HOURS_PER_DAY * WORK_DAYS_PER_MONTH
              for f in facilities for m in months)
    )
    
    log_message("Objective function set")
    check_memory_usage()
    
    # Constraints
    log_message("\nAdding constraints...")
    
    # 1. Demand satisfaction (in batches)
    log_message("Adding demand constraints...")
    constraint_count = 0
    for s in tqdm(stores, desc="Demand constraints"):
        for p in products:
            for m in months:
                demand_rows = demand_df[
                    (demand_df['StoreID'] == s) & 
                    (demand_df['SKU'] == p) & 
                    (demand_df['month'] == m)
                ]
                
                # Only create constraint if demand exists
                if not demand_rows.empty:
                    demand = demand_rows['Demand'].iloc[0]
                    model += lpSum(ship[f,s,p,m] for f in facilities) == demand
                    constraint_count += 1
                
                if constraint_count % 1000 == 0:
                    check_memory_usage()
    
    # 2. Facility capacity constraints (in batches)
    log_message("Adding facility capacity constraints...")
    for i in tqdm(range(0, len(facilities), batch_size), desc="Capacity constraints"):
        batch_facilities = facilities[i:i + batch_size]
        for f in batch_facilities:
            facility_size = facilities_df.loc[facilities_df['FacilityID'] == f, 'Size_SqFt'].iloc[0]
            for m in months:
                model += (
                    lpSum(ship[f,s,p,m] * PALLET_SPACE_SQFT 
                          for s in stores for p in products) <= 
                    facility_size * use_facility[f]
                )
        check_memory_usage()
    
    # 3. Labor capacity constraints (in batches)
    log_message("Adding labor constraints...")
    for i in tqdm(range(0, len(facilities), batch_size), desc="Labor constraints"):
        batch_facilities = facilities[i:i + batch_size]
        for f in batch_facilities:
            for m in months:
                model += (
                    lpSum(ship[f,s,p,m] * PALLET_PROCESS_TIME 
                          for s in stores for p in products) <= 
                    workers[f,m] * WORK_HOURS_PER_DAY * WORK_DAYS_PER_MONTH * EFFICIENCY_FACTOR
                )
        check_memory_usage()
    
    # 4. One delivery per store per month
    log_message("Adding delivery constraints...")
    for s in tqdm(stores, desc="Delivery constraints"):
        for m in months:
            # Ensure exactly one delivery per store per month
            model += lpSum(ship_binary[f,s,m] for f in facilities) == 1
            
            # Link shipments to binary indicators
            for f in facilities:
                model += (
                    lpSum(ship[f,s,p,m] for p in products) <= 
                    M * ship_binary[f,s,m]
                )
    
    end_time = time.time()
    log_message("\nModel creation complete")
    log_message(f"Total time: {(end_time - start_time):.1f} seconds")
    log_message(f"Total constraints: {len(model.constraints):,}")
    log_message(f"Total variables: {len(model.variables()):,}")
    
    return model, ship  # Return ship dictionary for results analysis

def analyze_facility_utilization(model, ship, facilities_df, demand_df):
    """Analyze facility utilization from optimization results"""
    log_message("\nAnalyzing facility utilization...")
    
    results = []
    for f in facilities_df['FacilityID']:
        if value(model.use_facility[f]) < 0.5:
            continue
            
        facility_size = facilities_df.loc[facilities_df['FacilityID'] == f, 'Size_SqFt'].iloc[0]
        monthly_utilization = {}
        
        # Calculate utilization by month
        for m in range(1, 13):
            space_used = sum(
                value(ship[f,s,p,m]) * PALLET_SPACE_SQFT
                for s in demand_df['StoreID'].unique()
                for p in demand_df['SKU'].unique()
                if (f,s,p,m) in ship
            )
            monthly_utilization[m] = space_used / facility_size * 100
        
        avg_utilization = sum(monthly_utilization.values()) / len(monthly_utilization)
        max_utilization = max(monthly_utilization.values())
        min_utilization = min(monthly_utilization.values())
        
        results.append({
            'FacilityID': f,
            'Location': facilities_df.loc[facilities_df['FacilityID'] == f, 'Location'].iloc[0],
            'Size_SqFt': facility_size,
            'Avg_Utilization': avg_utilization,
            'Max_Utilization': max_utilization,
            'Min_Utilization': min_utilization,
            'Monthly_Utilization': monthly_utilization
        })
        
        check_memory_usage()
    
    return results

def analyze_transportation_costs(model, ship, facilities_df, demand_df, transportation_rates):
    """Analyze transportation costs from optimization results"""
    log_message("\nAnalyzing transportation costs...")
    
    results = []
    for f in facilities_df['FacilityID']:
        if value(model.use_facility[f]) < 0.5:
            continue
            
        monthly_costs = {}
        monthly_shipments = {}
        
        # Calculate costs and shipments by month
        for m in range(1, 13):
            total_cost = sum(
                value(ship[f,s,p,m]) * transportation_rates.get((f,s), 0) / PALLETS_PER_TRUCK
                for s in demand_df['StoreID'].unique()
                for p in demand_df['SKU'].unique()
                if (f,s,p,m) in ship
            )
            
            total_pallets = sum(
                value(ship[f,s,p,m])
                for s in demand_df['StoreID'].unique()
                for p in demand_df['SKU'].unique()
                if (f,s,p,m) in ship
            )
            
            monthly_costs[m] = total_cost
            monthly_shipments[m] = total_pallets
        
        results.append({
            'FacilityID': f,
            'Location': facilities_df.loc[facilities_df['FacilityID'] == f, 'Location'].iloc[0],
            'Total_Cost': sum(monthly_costs.values()),
            'Total_Pallets': sum(monthly_shipments.values()),
            'Avg_Cost_Per_Pallet': (sum(monthly_costs.values()) / sum(monthly_shipments.values()) 
                                  if sum(monthly_shipments.values()) > 0 else 0),
            'Monthly_Costs': monthly_costs,
            'Monthly_Shipments': monthly_shipments
        })
        
        check_memory_usage()
    
    return results

def print_optimization_results(model, ship, facilities_df, demand_df, transportation_rates):
    """Print detailed optimization results with analysis"""
    if model.status != 1:  # Not optimal
        log_message("\nNo optimal solution found.")
        log_message(f"Status: {LpStatus[model.status]}")
        return
    
    log_message("\nOptimal solution found!")
    log_message(f"Total Cost: ${value(model.objective):,.2f}")
    
    # Analyze facility utilization
    utilization_results = analyze_facility_utilization(model, ship, facilities_df, demand_df)
    
    log_message("\nFacility Utilization Summary:")
    for facility in utilization_results:
        log_message(f"\n{facility['FacilityID']}: {facility['Location']}")
        log_message(f"- Size: {facility['Size_SqFt']:,} sq ft")
        log_message(f"- Average Utilization: {facility['Avg_Utilization']:.1f}%")
        log_message(f"- Utilization Range: {facility['Min_Utilization']:.1f}% - {facility['Max_Utilization']:.1f}%")
        
        if DETAILED_OUTPUT:
            log_message("- Monthly Utilization:")
            for month, util in facility['Monthly_Utilization'].items():
                log_message(f"  Month {month}: {util:.1f}%")
    
    # Analyze transportation costs
    transport_results = analyze_transportation_costs(model, ship, facilities_df, demand_df, transportation_rates)
    
    log_message("\nTransportation Cost Summary:")
    total_transport_cost = 0
    total_pallets = 0
    
    for facility in transport_results:
        total_transport_cost += facility['Total_Cost']
        total_pallets += facility['Total_Pallets']
        
        log_message(f"\n{facility['FacilityID']}: {facility['Location']}")
        log_message(f"- Total Cost: ${facility['Total_Cost']:,.2f}")
        log_message(f"- Total Pallets: {facility['Total_Pallets']:,}")
        log_message(f"- Average Cost per Pallet: ${facility['Avg_Cost_Per_Pallet']:.2f}")
        
        if DETAILED_OUTPUT:
            log_message("- Monthly Breakdown:")
            for month in range(1, 13):
                log_message(
                    f"  Month {month}: {facility['Monthly_Shipments'][month]:,} pallets, "
                    f"${facility['Monthly_Costs'][month]:,.2f}"
                )
    
    log_message(f"\nTotal Transportation Summary:")
    log_message(f"- Total Cost: ${total_transport_cost:,.2f}")
    log_message(f"- Total Pallets: {total_pallets:,}")
    log_message(f"- Overall Average Cost per Pallet: ${(total_transport_cost/total_pallets if total_pallets > 0 else 0):.2f}")
    
    # Calculate total facility costs
    total_facility_cost = sum(
        value(model.use_facility[f]) * facilities_df.loc[facilities_df['FacilityID'] == f, 'Monthly_Cost'].iloc[0]
        for f in facilities_df['FacilityID']
    )
    
    # Calculate total labor costs
    total_labor_cost = value(model.objective) - total_facility_cost - total_transport_cost
    
    log_message("\nOverall Cost Breakdown:")
    log_message(f"- Facility Costs: ${total_facility_cost:,.2f} ({total_facility_cost/value(model.objective)*100:.1f}%)")
    log_message(f"- Transportation Costs: ${total_transport_cost:,.2f} ({total_transport_cost/value(model.objective)*100:.1f}%)")
    log_message(f"- Labor Costs: ${total_labor_cost:,.2f} ({total_labor_cost/value(model.objective)*100:.1f}%)")
    log_message(f"- Total Costs: ${value(model.objective):,.2f}")

#%% Main Execution
if __name__ == "__main__":
    try:
        # Initialize logging
        log_message("\nStarting supply chain optimization...")
        start_time = time.time()
        
        # Load all datasets with error handling
        data_files = {
            'demand': 'demand.csv',
            'facilities': 'facilities.csv',
            'labor_cost': 'labor_cost.csv',
            'products': 'products.csv',
            'rates': 'rates.csv',
            'stores': 'stores.csv'
        }
        
        data = {}
        for key, filename in data_files.items():
            log_message(f"\nLoading {filename}...")
            filepath = os.path.join(DATA_PATH, filename)
            
            # Use chunking for large files
            if key in ['demand', 'rates']:
                chunks = []
                for chunk in pd.read_csv(filepath, chunksize=BATCH_SIZE):
                    chunks.append(chunk)
                    check_memory_usage()
                data[key] = pd.concat(chunks, ignore_index=True)
            else:
                df = safe_read_csv(filepath)
                if df is None:
                    raise Exception(f"Failed to load {filename}")
                data[key] = df
            
            log_message(f"Loaded {filename} with {len(data[key])} rows")
            log_message(f"Columns: {data[key].columns.tolist()}")
        
        # Extract dataframes
        demand_df = data['demand']
        facilities_df = data['facilities']
        labor_cost_df = data['labor_cost']
        products_df = data['products']
        rates_df = data['rates']
        stores_df = data['stores']
        
        del data  # Free up memory
        check_memory_usage()
        
        log_message("\nPreparing data for optimization...")
        
        log_message("1. Aggregating demand...")
        aggregated_demand = aggregate_demand(demand_df, level='monthly')
        log_message(f"Aggregated demand shape: {aggregated_demand.shape}")
        
        log_message("\n2. Selecting facilities...")
        # Use optimal selection mode with criteria
        facility_criteria = {
            'min_size': 40000,  # Reduced from 50000
            'max_cost': 20,     # Increased from 15
            'states': None      # Consider all states
        }
        selected_facilities = select_facilities(facilities_df, mode='optimal', criteria=facility_criteria)
        
        if selected_facilities is None:
            raise Exception("No facilities selected! Check selection criteria.")
        
        log_message("\n3. Creating rate model...")
        rate_model = create_rate_model(rates_df, stores_df)
        
        log_message("\n4. Creating transportation matrix...")
        transportation_rates = create_transportation_matrix(selected_facilities, stores_df, rate_model)
        
        log_message("\n5. Creating optimization model...")
        model, ship = create_optimization_model(selected_facilities, aggregated_demand, 
                                             transportation_rates, labor_cost_df)
        
        log_message("\n6. Optimizing...")
        # Set solver parameters for better performance
        solver = PULP_CBC_CMD(msg=1, timeLimit=3600, gapRel=0.01)
        model.solve(solver)
        
        print_optimization_results(model, ship, selected_facilities, aggregated_demand, transportation_rates)
        
        end_time = time.time()
        total_time = end_time - start_time
        log_message(f"\nTotal execution time: {total_time/60:.1f} minutes")
        
    except Exception as e:
        log_message(f"\nError during execution: {str(e)}")
        raise

import os
import pandas as pd
import numpy as np
from pulp import *
from sklearn.linear_model import LinearRegression
from math import radians, sin, cos, sqrt, atan2

#%% Configuration and Constants
# Constants
DATA_PATH = r'C:\Users\k_pow\OneDrive\Documents\MIT\MITx SCM\IAP 2025\SCM275x\Assignment Files\Data'
PALLET_SPACE_SQFT = 13  # Square feet per pallet position
PALLET_PROCESS_TIME = 0.5  # Hours to process one pallet
WORK_HOURS_PER_DAY = 8
WORK_DAYS_PER_MONTH = 22
EFFICIENCY_FACTOR = 0.85
PALLETS_PER_TRUCK = 26
M = 100000  # Big-M constant for binary constraints

# Output configuration
DETAILED_OUTPUT = True  # Enable detailed output with cost breakdowns

#%% Helper Functions
def safe_read_csv(filepath):
    """Safely read a CSV file with error handling"""
    try:
        df = pd.read_csv(filepath)
        return df
    except Exception as e:
        print(f"Error reading {filepath}: {str(e)}")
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

def create_rate_model(rates_df, stores_df):
    """Create a regression model for transportation rates"""
    # Create a mapping of city,state to coordinates
    location_coords = {}
    for _, store in stores_df.iterrows():
        location_key = f"{store['City']},{store['State']}"
        location_coords[location_key] = {
            'Latitude': store['Latitude'],
            'Longitude': store['Longitude']
        }
    
    # Extract origin and destination coordinates
    origins = []
    destinations = []
    costs = []
    
    for _, row in rates_df.iterrows():
        try:
            # Parse origin and destination with state
            origin_parts = row['Origin'].strip().split(',')
            dest_parts = row['Destination'].strip().split(',')
            
            if len(origin_parts) != 2 or len(dest_parts) != 2:
                print(f"Warning: Invalid location format for rate: {row['Origin']} to {row['Destination']}")
                continue
                
            origin_key = f"{origin_parts[0].strip()},{origin_parts[1].strip()}"
            dest_key = f"{dest_parts[0].strip()},{dest_parts[1].strip()}"
            
            # Get coordinates from our mapping
            if origin_key not in location_coords or dest_key not in location_coords:
                print(f"Warning: Location not found in stores: {origin_key} or {dest_key}")
                continue
            
            origin_loc = location_coords[origin_key]
            dest_loc = location_coords[dest_key]
            
            distance = haversine_distance(
                origin_loc['Latitude'], origin_loc['Longitude'],
                dest_loc['Latitude'], dest_loc['Longitude']
            )
            
            origins.append([distance])
            destinations.append([distance])
            costs.append(row['Cost_FTL'])
            
        except Exception as e:
            print(f"Warning: Skipping rate for {row['Origin']} to {row['Destination']}: {str(e)}")
            continue
    
    if not origins:
        print("Warning: No valid rates found. Using simple distance-based model.")
        # Create a simple model: cost = $2.5 per mile + $500 base cost
        model = LinearRegression()
        model.coef_ = np.array([2.5])
        model.intercept_ = 500.0
        return model
    
    # Create and fit the model
    model = LinearRegression()
    model.fit(np.array(origins), np.array(costs))
    
    print(f"Rate model created with coefficients: {model.coef_[0]:.2f} $/mile + ${model.intercept_:.2f} base cost")
    return model

def get_location_coordinates(location, stores_df):
    """Get coordinates for a location, with fallback to state average or US center"""
    try:
        city, state = [part.strip() for part in location.split(',')]
        
        # Try exact city match first
        facility_loc = stores_df[
            (stores_df['City'].str.strip() == city) & 
            (stores_df['State'].str.strip() == state)
        ]
        
        if not facility_loc.empty:
            coords = facility_loc.iloc[0]
            return coords['Latitude'], coords['Longitude'], None
            
        # Try state average
        state_stores = stores_df[stores_df['State'].str.strip() == state]
        if not state_stores.empty:
            avg_lat = state_stores['Latitude'].mean()
            avg_lon = state_stores['Longitude'].mean()
            return avg_lat, avg_lon, f"Using state average coordinates for {state}"
            
        # Fallback to geographic center of US
        return 39.8283, -98.5795, f"Using US center coordinates (no stores in {state})"
        
    except Exception as e:
        return 39.8283, -98.5795, f"Error processing location {location}: {str(e)}"

def create_transportation_matrix(facilities_df, stores_df, rate_model):
    """Create matrix of transportation rates between facilities and stores"""
    rates = {}
    
    # Pre-calculate store coordinates for efficiency
    store_coords = {
        store['StoreID']: (store['Latitude'], store['Longitude'])
        for _, store in stores_df.iterrows()
    }
    
    for _, facility in facilities_df.iterrows():
        facility_id = facility['FacilityID']
        
        # Get facility coordinates with fallback options
        fac_lat, fac_lon, warning = get_location_coordinates(facility['Location'], stores_df)
        if warning:
            print(f"Warning for {facility_id}: {warning}")
        
        for store_id, (store_lat, store_lon) in store_coords.items():
            try:
                distance = haversine_distance(fac_lat, fac_lon, store_lat, store_lon)
                rate = rate_model.predict([[distance]])[0]
                rates[(facility_id, store_id)] = rate
                
            except Exception as e:
                print(f"Warning: Error calculating rate for {facility_id} to {store_id}: {str(e)}")
                # Use a distance-based fallback rate
                rates[(facility_id, store_id)] = distance * 2.5 + 500  # $2.5/mile + $500 base
    
    if not rates:
        print("Warning: No valid rates created. Using default rate of $1000 per shipment")
        for _, facility in facilities_df.iterrows():
            for store_id in store_coords:
                rates[(facility['FacilityID'], store_id)] = 1000
    
    return rates

def aggregate_demand(demand_df, level='monthly'):
    """Aggregate demand based on specified level"""
    if level == 'monthly':
        # Group by store, SKU, and month
        grouped = demand_df.groupby(['StoreID', 'SKU', 'month'])['Demand'].sum().reset_index()
        return grouped
    else:
        raise ValueError(f"Unsupported aggregation level: {level}")

def select_facilities(facilities_df, mode='baseline'):
    """Select facilities based on specified mode"""
    if mode == 'baseline':
        selected = facilities_df[facilities_df['Current'] == 1].copy()
        print(f"Selected {len(selected)} current facilities")
        return selected
    elif mode == 'all':
        print(f"Selected all {len(facilities_df)} facilities")
        return facilities_df.copy()
    else:
        raise ValueError(f"Unsupported facility selection mode: {mode}")

def calculate_facility_costs(facilities_df):
    """Calculate monthly costs for each facility"""
    facilities_df['Monthly_Cost'] = facilities_df['Size_SqFt'] * (
        facilities_df['RentCost_SqFt'] + 
        facilities_df['UtilitiesOpsCost_SqFt']
    )
    return facilities_df

def create_optimization_model(facilities_df, demand_df, transportation_rates, labor_cost_df):
    """Create and solve the supply chain optimization model using PuLP"""
    
    print("Creating optimization model...")
    model = LpProblem("Supply Chain Optimization", LpMinimize)
    
    # Sets
    facilities = facilities_df['FacilityID'].tolist()
    stores = demand_df['StoreID'].unique().tolist()
    products = demand_df['SKU'].unique().tolist()
    months = range(1, 13)
    
    print(f"Problem size:")
    print(f"- Facilities: {len(facilities)}")
    print(f"- Stores: {len(stores)}")
    print(f"- Products: {len(products)}")
    print(f"- Months: {len(list(months))}")
    
    # Decision Variables
    print("\nCreating decision variables...")
    
    # Main variables
    ship = LpVariable.dicts("ship", 
                           ((f,s,p,m) for f in facilities for s in stores 
                            for p in products for m in months),
                           lowBound=0, cat='Integer')
    
    use_facility = LpVariable.dicts("use_facility",
                                   facilities,
                                   cat='Binary')
    model.use_facility = use_facility  # Store for access after optimization
    
    workers = LpVariable.dicts("workers",
                              ((f,m) for f in facilities for m in months),
                              lowBound=0, cat='Integer')
    
    ship_binary = LpVariable.dicts("ship_binary",
                                  ((f,s,m) for f in facilities for s in stores 
                                   for m in months),
                                  cat='Binary')
    
    print("Decision variables created")
    
    # Objective Function
    print("\nSetting objective function...")
    model += (
        # Facility costs
        lpSum(use_facility[f] * facilities_df.loc[facilities_df['FacilityID'] == f, 'Monthly_Cost'].iloc[0] 
              for f in facilities) +
        # Transportation costs
        lpSum(ship[f,s,p,m] * transportation_rates.get((f,s), 0) / PALLETS_PER_TRUCK
              for f in facilities for s in stores for p in products for m in months) +
        # Labor costs
        lpSum(workers[f,m] * labor_cost_df.loc[
            labor_cost_df['Location'].str.contains(
                facilities_df.loc[facilities_df['FacilityID'] == f, 'Location'].iloc[0].split(',')[0]
            ), 'Local Labor Cost (USD/hour)'
        ].iloc[0] * WORK_HOURS_PER_DAY * WORK_DAYS_PER_MONTH
              for f in facilities for m in months)
    )
    print("Objective function set")
    
    # Constraints
    print("\nAdding constraints...")
    
    # 1. Demand satisfaction
    print("Adding demand constraints...")
    for s in stores:
        for p in products:
            for m in months:
                try:
                    demand = demand_df[
                        (demand_df['StoreID'] == s) & 
                        (demand_df['SKU'] == p) & 
                        (demand_df['month'] == m)
                    ]['Demand'].iloc[0]
                except:
                    demand = 0
                
                model += lpSum(ship[f,s,p,m] for f in facilities) == demand
    
    # 2. Facility capacity constraints
    print("Adding facility capacity constraints...")
    for f in facilities:
        facility_size = facilities_df.loc[facilities_df['FacilityID'] == f, 'Size_SqFt'].iloc[0]
        for m in months:
            model += (
                lpSum(ship[f,s,p,m] * PALLET_SPACE_SQFT 
                      for s in stores for p in products) <= 
                facility_size * use_facility[f]
            )
    
    # 3. Labor capacity constraints
    print("Adding labor capacity constraints...")
    for f in facilities:
        for m in months:
            model += (
                lpSum(ship[f,s,p,m] * PALLET_PROCESS_TIME 
                      for s in stores for p in products) <= 
                workers[f,m] * WORK_HOURS_PER_DAY * WORK_DAYS_PER_MONTH * EFFICIENCY_FACTOR
            )
    
    # 4. Link shipments to binary indicators
    print("Adding monthly delivery constraints...")
    for f in facilities:
        for s in stores:
            for m in months:
                model += (
                    lpSum(ship[f,s,p,m] for p in products) <= 
                    M * ship_binary[f,s,m]
                )
    
    print("Model creation complete")
    print(f"Total constraints: {len(model.constraints)}")
    print(f"Total variables: {len(model.variables())}")
    
    return model

def print_optimization_results(model, facilities_df, demand_df, transportation_rates):
    """Print detailed optimization results"""
    if model.status != 1:  # Not optimal
        print("\nNo optimal solution found.")
        print(f"Status: {LpStatus[model.status]}")
        return
        
    print("\nOptimal solution found!")
    print(f"Total Cost: ${value(model.objective):,.2f}")
    
    # Facility Selection Results
    print("\nSelected Facilities:")
    total_facility_cost = 0
    for f in facilities_df['FacilityID']:
        if value(model.use_facility[f]) > 0.5:
            monthly_cost = facilities_df.loc[facilities_df['FacilityID'] == f, 'Monthly_Cost'].iloc[0]
            total_facility_cost += monthly_cost
            print(f"- {f}: {facilities_df.loc[facilities_df['FacilityID'] == f, 'Location'].iloc[0]}")
            print(f"  Monthly Cost: ${monthly_cost:,.2f}")
    
    print(f"\nTotal Facility Costs: ${total_facility_cost:,.2f}")
    
    if DETAILED_OUTPUT:
        # Transportation Cost Analysis
        print("\nTransportation Cost Analysis:")
        total_transport_cost = 0
        for f in facilities_df['FacilityID']:
            if value(model.use_facility[f]) > 0.5:
                facility_transport_cost = sum(
                    value(ship[f,s,p,m]) * transportation_rates.get((f,s), 0) / PALLETS_PER_TRUCK
                    for s in demand_df['StoreID'].unique()
                    for p in demand_df['SKU'].unique()
                    for m in range(1, 13)
                )
                total_transport_cost += facility_transport_cost
                print(f"- {f} Transportation Cost: ${facility_transport_cost:,.2f}")
        
        print(f"\nTotal Transportation Costs: ${total_transport_cost:,.2f}")
        
        # Labor Cost Analysis
        print("\nLabor Utilization Analysis:")
        total_labor_cost = value(model.objective) - total_facility_cost - total_transport_cost
        print(f"Total Labor Costs: ${total_labor_cost:,.2f}")

#%% Main Execution
if __name__ == "__main__":
    # Set to True to run with reduced dataset for testing
    TEST_MODE = True
    
    print("Loading data files...")
    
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
        print(f"\nLoading {filename}...")
        filepath = os.path.join(DATA_PATH, filename)
        df = safe_read_csv(filepath)
        if df is None:
            raise Exception(f"Failed to load {filename}")
        data[key] = df
        print(f"Loaded {filename} with {len(df)} rows")
        print(f"Columns: {df.columns.tolist()}")
    
    # Extract dataframes
    demand_df = data['demand']
    facilities_df = data['facilities']
    labor_cost_df = data['labor_cost']
    products_df = data['products']
    rates_df = data['rates']
    stores_df = data['stores']
    
    # Calculate facility costs
    facilities_df = calculate_facility_costs(facilities_df)
    
    if TEST_MODE:
        print("\nRunning in test mode with reduced dataset...")
        # Convert month names to numbers if needed
        if demand_df['month'].dtype == object:
            month_map = {
                'January': 1, 'February': 2, 'March': 3, 'April': 4,
                'May': 5, 'June': 6, 'July': 7, 'August': 8,
                'September': 9, 'October': 10, 'November': 11, 'December': 12
            }
            demand_df['month'] = demand_df['month'].map(month_map)
        
        # Take first 2 months only
        demand_df = demand_df[demand_df['month'] <= 2]
        
        # Take subset of stores (10%)
        store_sample = stores_df['StoreID'].sample(n=20, random_state=42)
        stores_df = stores_df[stores_df['StoreID'].isin(store_sample)]
        demand_df = demand_df[demand_df['StoreID'].isin(store_sample)]
        
        # Take subset of products (10%)
        product_sample = products_df['SKU'].sample(n=5, random_state=42)
        products_df = products_df[products_df['SKU'].isin(product_sample)]
        demand_df = demand_df[demand_df['SKU'].isin(product_sample)]
        
        print(f"Reduced dataset size:")
        print(f"- Months: 2")
        print(f"- Stores: {len(stores_df)}")
        print(f"- Products: {len(products_df)}")
        print(f"- Demand rows: {len(demand_df)}")
    
    print("\nPreparing data for optimization...")
    print("1. Aggregating demand...")
    aggregated_demand = aggregate_demand(demand_df, level='monthly')
    print(f"Aggregated demand shape: {aggregated_demand.shape}")
    
    print("\n2. Selecting facilities...")
    selected_facilities = select_facilities(facilities_df, mode='baseline')
    print(f"Selected {len(selected_facilities)} facilities")
    
    print("\n3. Creating rate model...")
    rate_model = create_rate_model(rates_df, stores_df)
    print("Rate model created")
    
    print("\n4. Creating transportation matrix...")
    transportation_rates = create_transportation_matrix(selected_facilities, stores_df, rate_model)
    print(f"Created transportation rates for {len(transportation_rates)} facility-store pairs")
    
    print("\n5. Creating and solving optimization model...")
    model = create_optimization_model(selected_facilities, aggregated_demand, transportation_rates, labor_cost_df)
    
    print("\n6. Optimizing...")
    model.solve(PULP_CBC_CMD(msg=1))
    
    print_optimization_results(model, selected_facilities, aggregated_demand, transportation_rates)

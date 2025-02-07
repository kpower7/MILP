import os
import pandas as pd
import numpy as np
from pulp import *
from sklearn.linear_model import LinearRegression
from math import radians, sin, cos, sqrt, atan2
import folium
import folium.plugins as plugins

#%% Configuration and Constants
# Constants
DATA_PATH = r'C:\Users\k_pow\OneDrive\Documents\MIT\MITx SCM\IAP 2025\SCM275x\Assignment Files\Data'
PALLET_SPACE_SQFT = 25  # Square feet per pallet position including aisles and maneuvering space
PALLET_PROCESS_TIME = 0.5  # Hours to process one pallet
WORK_HOURS_PER_DAY = 8
WORK_DAYS_PER_MONTH = 22
EFFICIENCY_FACTOR = 0.8
PALLETS_PER_TRUCK = 26  # Maximum pallets per truck, but partial loads allowed
M = 1000000  # Big-M constant for binary constraints

# SKU to Pallet Conversion (added)
CASES_PER_PALLET = 48  # Default cases per pallet if not specified in products_df
MIN_SHIPMENT_PALLETS = 0.1  # Allow very small partial loads

# Output configuration
DETAILED_OUTPUT = True  # Enable detailed output with cost breakdowns

#%% Helper Functions
def safe_read_csv(filepath, chunksize=None):
    """Safely read a CSV file with error handling and chunking support"""
    try:
        if chunksize:
            chunks = []
            for chunk in pd.read_csv(filepath, chunksize=chunksize):
                chunks.append(chunk)
            return pd.concat(chunks)
        else:
            return pd.read_csv(filepath)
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
    """Create a regression model for transportation rates with better error handling"""
    # Filter out missing lanes
    valid_rates = rates_df.dropna(subset=['Cost_FTL', 'Cost_LTL'])
    
    # Create features
    X = []  # Distance
    y = []  # Cost
    
    for _, row in valid_rates.iterrows():
        try:
            origin_coords = get_location_coordinates(row['Origin'], stores_df)
            dest_coords = get_location_coordinates(row['Destination'], stores_df)
            
            if origin_coords and dest_coords:
                distance = haversine_distance(*origin_coords, *dest_coords)
                X.append([distance])
                y.append(row['Cost_FTL'])
        except Exception as e:
            continue
    
    if not X:
        print("Warning: No valid rates found. Using fallback rate of $2/mile")
        return lambda x: float(x) * 2.0  # $2 per mile as fallback
        
    X = np.array(X)
    y = np.array(y)
    model = LinearRegression()
    model.fit(X, y)
    
    # Create a predict function that handles single values
    def predict_rate(x):
        if isinstance(x, (int, float)):
            x = np.array([[float(x)]])
        return float(model.predict(x)[0])
    
    return predict_rate

def get_location_coordinates(location_str, stores_df):
    """Get coordinates for a location string by matching with stores data"""
    # Split location into city and state
    if ',' not in location_str:
        return None
        
    city, state = location_str.split(',')
    city = city.strip()
    state = state.strip()
    
    # Look for matching store
    matching_stores = stores_df[
        (stores_df['City'].str.strip() == city) & 
        (stores_df['State'].str.strip() == state)
    ]
    
    if len(matching_stores) > 0:
        # Use first matching store's coordinates
        store = matching_stores.iloc[0]
        return [float(store['Latitude']), float(store['Longitude'])]
    else:
        # If no match found, try to find any store in the same state
        state_stores = stores_df[stores_df['State'].str.strip() == state]
        if len(state_stores) > 0:
            # Use average coordinates of all stores in the state
            avg_lat = state_stores['Latitude'].mean()
            avg_lon = state_stores['Longitude'].mean()
            return [float(avg_lat), float(avg_lon)]
        else:
            # Use center of continental US as fallback
            return [39.8283, -98.5795]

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
        fac_lat, fac_lon = get_location_coordinates(facility['Location'], stores_df)
        
        for store_id, (store_lat, store_lon) in store_coords.items():
            try:
                distance = haversine_distance(fac_lat, fac_lon, store_lat, store_lon)
                rate = rate_model(distance)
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

def select_facilities(facilities_df, mode='optimal'):
    """Select facilities based on mode with more flexibility"""
    if mode == 'optimal':
        return facilities_df  # Allow all facilities
    elif mode == 'baseline':
        return facilities_df[facilities_df['Current'] == 1]
    else:
        raise ValueError("Invalid mode")

def calculate_facility_costs(facilities_df):
    """Calculate monthly costs for each facility"""
    facilities_df['Monthly_Cost'] = facilities_df['Size_SqFt'] * (
        facilities_df['RentCost_SqFt'] + 
        facilities_df['UtilitiesOpsCost_SqFt']
    )
    return facilities_df

def create_optimization_model(facilities_df, demand_df, transportation_rates, products_df):
    """Create and solve the supply chain optimization model"""
    print("Creating optimization model...")
    
    # Create the model
    model = LpProblem("Supply_Chain_Optimization", LpMinimize)
    
    # Get unique values for indexing
    facilities = facilities_df['FacilityID'].unique()
    stores = demand_df['StoreID'].unique()
    months = demand_df['month'].unique()
    products = demand_df['SKU'].unique()
    
    print(f"\nModel Size:")
    print(f"- Facilities: {len(facilities)}")
    print(f"- Stores: {len(stores)}")
    print(f"- SKUs: {len(products)}")
    print(f"- Months: {len(months)}")
    
    # Create SKU to pallet conversion dictionary
    sku_to_pallet = {}
    for p in products:
        if p in products_df.index:
            # Try different column names that might exist
            if 'Cases_Per_Pallet' in products_df.columns:
                cases_per_pallet = products_df.loc[p, 'Cases_Per_Pallet']
            elif 'SKUs/pallet' in products_df.columns:
                cases_per_pallet = products_df.loc[p, 'SKUs/pallet']
            else:
                print(f"Warning: No pallet conversion column found for SKU {p}, using default")
                cases_per_pallet = CASES_PER_PALLET
            
            handling_hours = PALLET_PROCESS_TIME  # Use standard handling time per pallet
        else:
            print(f"Warning: SKU {p} not found in products_df, using defaults")
            cases_per_pallet = CASES_PER_PALLET
            handling_hours = PALLET_PROCESS_TIME
        sku_to_pallet[p] = {
            'cases_per_pallet': cases_per_pallet,
            'handling_hours': handling_hours
        }
    
    # Print SKU to pallet conversion info
    print("\nSKU to Pallet Conversion:")
    for p, info in sku_to_pallet.items():
        print(f"- SKU {p}: {info['cases_per_pallet']} cases/pallet, {info['handling_hours']} hours/pallet")
    
    # Decision Variables
    facility_open = LpVariable.dicts("facility_open", facilities, cat='Binary')
    ship_binary = LpVariable.dicts("ship_binary", [(f, s, m) for f in facilities for s in stores for m in months], cat='Binary')
    ship_qty = LpVariable.dicts("ship_qty", [(f, s, p, m) for f in facilities for s in stores for p in products for m in months], lowBound=0)
    
    # Group demand for efficient lookup
    demand_groups = demand_df.groupby(['StoreID', 'SKU', 'month'])
    
    # Print demand summary
    print("\nDemand Summary:")
    total_demand = {m: 0 for m in months}
    total_pallets = {m: 0 for m in months}
    for s in stores:
        for p in products:
            for m in months:
                try:
                    demand_val = demand_groups.get_group((s, p, m))['Demand'].sum()
                    if demand_val > 0:
                        pallets = demand_val / sku_to_pallet[p]['cases_per_pallet']
                        total_demand[m] += demand_val
                        total_pallets[m] += pallets
                        print(f"- Store {s}, SKU {p}, Month {m}: {demand_val} cases ({pallets:.1f} pallets)")
                except KeyError:
                    continue
    
    print("\nMonthly Totals:")
    for m in months:
        print(f"Month {m}: {total_demand[m]} cases ({total_pallets[m]:.1f} pallets)")
    
    # Print facility capacity
    print("\nFacility Monthly Capacity:")
    total_capacity = 0
    for f in facilities:
        facility_size = facilities_df.loc[facilities_df['FacilityID'] == f, 'Size_SqFt'].iloc[0]
        max_pallets = facility_size / PALLET_SPACE_SQFT
        total_capacity += max_pallets
        print(f"- Facility {f}: {facility_size} sqft ({max_pallets:.1f} pallets)")
    
    print(f"Total Monthly Capacity: {total_capacity:.1f} pallets")
    
    # Check capacity by month
    for m in months:
        if total_capacity < total_pallets[m]:
            print(f"\nWARNING: Month {m} - Total capacity ({total_capacity:.1f} pallets) is less than demand ({total_pallets[m]:.1f} pallets)")
    
    # Objective Function
    model += (
        # Facility costs (monthly)
        lpSum(facility_open[f] * facilities_df.loc[facilities_df['FacilityID'] == f, 'Monthly_Cost'].iloc[0]
              for f in facilities) +
        # Transportation costs (multiply by inverse instead of divide)
        lpSum(transportation_rates.get((f, s), M) * 
              lpSum(ship_qty[f, s, p, m] * (1.0 / sku_to_pallet[p]['cases_per_pallet'])
                    for p in products) 
              for f in facilities for s in stores for m in months)
    )
    
    # Constraints
    print("\nAdding Constraints...")
    
    # Demand satisfaction with safe handling
    demand_constraints = 0
    for s in stores:
        for p in products:
            for m in months:
                try:
                    demand_val = demand_groups.get_group((s, p, m))['Demand'].sum()
                except KeyError:
                    demand_val = 0
                
                if demand_val > 0:
                    model += lpSum(ship_qty[f, s, p, m] for f in facilities) == demand_val
                    demand_constraints += 1
    
    print(f"- Added {demand_constraints} demand satisfaction constraints")
    
    # Warehouse capacity (monthly)
    capacity_constraints = 0
    for f in facilities:
        facility_size = facilities_df.loc[facilities_df['FacilityID'] == f, 'Size_SqFt'].iloc[0]
        max_pallets = facility_size / PALLET_SPACE_SQFT
        
        for m in months:
            model += (
                lpSum(ship_qty[f, s, p, m] * (1.0 / sku_to_pallet[p]['cases_per_pallet'])
                      for s in stores for p in products) <= max_pallets * facility_open[f]
            )
            capacity_constraints += 1
    
    print(f"- Added {capacity_constraints} warehouse capacity constraints")
    
    # Labor capacity with overtime allowance (monthly)
    labor_constraints = 0
    for f in facilities:
        # Calculate workers based on facility size
        facility_size = facilities_df.loc[facilities_df['FacilityID'] == f, 'Size_SqFt'].iloc[0]
        workers = max(1, int(facility_size / 10000))  # 1 worker per 10,000 sqft
        
        # Calculate monthly labor hours (with 20% overtime allowance)
        labor_hours = (WORK_HOURS_PER_DAY * WORK_DAYS_PER_MONTH * EFFICIENCY_FACTOR *
                      workers * 1.2)  # 20% overtime
        
        print(f"- Facility {f}: {workers} workers, {labor_hours:.1f} available hours/month")
        
        for m in months:
            # Calculate total handling time needed for the month
            model += (
                lpSum(ship_qty[f, s, p, m] * (1.0 / sku_to_pallet[p]['cases_per_pallet']) * 
                     sku_to_pallet[p]['handling_hours']
                      for s in stores for p in products) <= labor_hours * facility_open[f]
            )
            labor_constraints += 1
    
    print(f"- Added {labor_constraints} labor capacity constraints")
    
    # Shipping constraints (at least one shipment per month if demand exists)
    shipping_constraints = 0
    for s in stores:
        for m in months:
            # Check if there's any demand for this store in this month
            store_month_demand = demand_df[
                (demand_df['StoreID'] == s) & 
                (demand_df['month'] == m)
            ]['Demand'].sum()
            
            if store_month_demand > 0:
                # At least one facility must ship if there's demand
                model += lpSum(ship_binary[f, s, m] for f in facilities) >= 1
                shipping_constraints += 1
                
                # Link ship_binary to ship_qty with partial loads allowed
                for f in facilities:
                    # Convert cases to pallets for minimum shipment size
                    model += (
                        lpSum(ship_qty[f, s, p, m] * (1.0 / sku_to_pallet[p]['cases_per_pallet'])
                              for p in products) >= MIN_SHIPMENT_PALLETS * ship_binary[f, s, m]
                    )
                    model += (
                        lpSum(ship_qty[f, s, p, m] * (1.0 / sku_to_pallet[p]['cases_per_pallet'])
                              for p in products) <= M * ship_binary[f, s, m]
                    )
                    shipping_constraints += 2
    
    print(f"- Added {shipping_constraints} shipping constraints")
    
    # Print model statistics
    print(f"\nModel Statistics:")
    print(f"- Variables: {len(model.variables())}")
    print(f"- Constraints: {len(model.constraints)}")
    
    # Debug output
    print("\nVariable names:")
    for var in model.variables():
        print(f"- {var.name}")
        
    return model, sku_to_pallet, facility_open, ship_qty

def print_optimization_results(model, sku_to_pallet, facilities, stores, months, products, facility_open, ship_qty):
    """Print optimization results including facility selection and shipment quantities"""
    print("\nOptimal solution found!")
    print(f"Total Cost: ${pulp.value(model.objective):.2f}\n")

    # Print selected facilities
    print("Selected Facilities:")
    for f in facilities:
        if pulp.value(facility_open[f]) > 0.5:  # Binary variable threshold
            print(f"- {f}")
    print()

    # Calculate and print shipment summary
    total_pallets = 0
    print("Shipment Summary:")
    for f in facilities:
        for s in stores:
            for p in products:
                for t in months:
                    qty = pulp.value(ship_qty[f, s, p, t])
                    if qty > 0:
                        pallets = qty / sku_to_pallet[p]['cases_per_pallet']
                        total_pallets += pallets
                        print(f"- {f} to {s}: {p} Month {t}: {qty:.1f} cases ({pallets:.1f} pallets)")

    print(f"\nTotal Pallets Shipped: {total_pallets:.1f}")

def visualize_network_on_map(facilities_df, stores_df, model, ship_qty):
    """Visualize the supply chain network on an interactive map"""
    # Create a map centered on the US
    map_center = [39.8283, -98.5795]  # Center of the continental US
    m = folium.Map(location=map_center, zoom_start=4)
    
    # Get selected facilities
    selected_facilities = []
    for var in model.variables():
        if var.name.startswith('facility_open') and value(var) > 0.5:
            facility = var.name.split('_')[-1]
            selected_facilities.append(facility)
    
    # Add facilities to the map
    for _, facility in facilities_df.iterrows():
        is_selected = facility['FacilityID'] in selected_facilities
        color = 'red' if is_selected else 'gray'
        icon = plugins.BeautifyIcon(
            icon='warehouse',
            border_color=color,
            text_color=color,
            background_color='white',
            icon_shape='circle'
        )
        popup_text = f"<b>{facility['FacilityID']}</b><br>{facility['Location']}<br>Size: {facility['Size_SqFt']:,} sqft"
        
        # Get coordinates from the location string
        coords = get_location_coordinates(facility['Location'], stores_df)
        if coords:
            lat, lon = coords
            folium.Marker(
                [lat, lon],
                popup=folium.Popup(popup_text, max_width=200),
                icon=icon
            ).add_to(m)
    
    # Add stores to the map
    for _, store in stores_df.iterrows():
        icon = plugins.BeautifyIcon(
            icon='store',
            border_color='blue',
            text_color='blue',
            background_color='white',
            icon_shape='circle'
        )
        popup_text = f"<b>{store['StoreID']}</b><br>{store['City']}, {store['State']}"
        folium.Marker(
            [store['Latitude'], store['Longitude']],
            popup=folium.Popup(popup_text, max_width=200),
            icon=icon
        ).add_to(m)
    
    # Calculate total shipments between each facility-store pair
    shipment_totals = {}
    max_shipment = 0
    
    for var_name, var_value in ship_qty.items():
        if value(var_value) > 0:
            facility_id, store_id = var_name[0], var_name[1]
            key = (facility_id, store_id)
            if key not in shipment_totals:
                shipment_totals[key] = 0
            shipment_totals[key] += value(var_value)
            max_shipment = max(max_shipment, shipment_totals[key])
    
    # Add arcs from selected facilities to their assigned stores
    for (facility_id, store_id), total_shipment in shipment_totals.items():
        # Get facility coordinates
        facility_data = facilities_df[facilities_df['FacilityID'] == facility_id]
        if len(facility_data) > 0:
            facility_row = facility_data.iloc[0]
            facility_coords = get_location_coordinates(facility_row['Location'], stores_df)
            
            # Get store coordinates
            store_data = stores_df[stores_df['StoreID'] == store_id]
            if len(store_data) > 0:
                store_row = store_data.iloc[0]
                store_coords = [store_row['Latitude'], store_row['Longitude']]
                
                # Draw arc if we have both coordinates
                if facility_coords and store_coords:
                    # Scale line weight based on shipment volume
                    weight = 1 + (total_shipment / max_shipment) * 5
                    
                    # Create tooltip with shipment info
                    tooltip = f"{facility_id} → {store_id}<br>Total Shipment: {total_shipment:.1f} cases"
                    
                    # Draw the shipping lane
                    folium.PolyLine(
                        [facility_coords, store_coords],
                        weight=weight,
                        color='red',
                        opacity=0.5,
                        tooltip=tooltip
                    ).add_to(m)
    
    # Add a legend
    legend_html = '''
    <div style="position: fixed; 
                bottom: 50px; left: 50px; width: 150px; height: 90px; 
                border:2px solid grey; z-index:9999; 
                background-color:white;
                padding: 10px;
                font-size: 14px;">
        <b>Legend</b><br>
        <i class="fa fa-square" style="color:red;"></i> Selected Facility<br>
        <i class="fa fa-square" style="color:gray;"></i> Unused Facility<br>
        <i class="fa fa-square" style="color:blue;"></i> Store<br>
        Line thickness indicates shipment volume
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))
    
    # Save the map
    output_dir = os.path.dirname(os.path.abspath(__file__))
    map_file = os.path.join(output_dir, 'supply_chain_network.html')
    m.save(map_file)
    print(f"\nNetwork map saved to: {map_file}")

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
    model, sku_to_pallet, facility_open, ship_qty = create_optimization_model(selected_facilities, aggregated_demand, transportation_rates, products_df)
    
    print("\n6. Optimizing...")
    model.solve(PULP_CBC_CMD(msg=1))
    
    print_optimization_results(model, sku_to_pallet, 
                           selected_facilities['FacilityID'].unique(), 
                           aggregated_demand['StoreID'].unique(), 
                           aggregated_demand['month'].unique(), 
                           aggregated_demand['SKU'].unique(),
                           facility_open,
                           ship_qty)

    visualize_network_on_map(facilities_df, stores_df, model, ship_qty)

# -*- coding: utf-8 -*-
"""
Supply Chain Network Optimization using Gurobi MILP
=================================================
This model optimizes a retail supply chain network considering facilities,
transportation, and labor costs while respecting various operational constraints.

Key Features:
- Handles 109,080 demand entries (can be aggregated)
- Supports 70 potential facilities
- Includes all transportation lanes with rate inference
- Considers seasonal demand patterns
- Supports facility selection flexibility
"""

#%% Imports
import os
import pandas as pd
import numpy as np
import gurobipy as gp
from gurobipy import GRB
import folium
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

#%% Helper Functions
def safe_read_csv(filepath):
    """Safely read a CSV file with error handling"""
    try:
        return pd.read_csv(filepath)
    except Exception as e:
        print(f"Error reading {filepath}: {str(e)}")
        return None

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate the great circle distance between two points in kilometers"""
    R = 6371  # Earth's radius in kilometers
    
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    distance = R * c
    
    return distance * 0.621371  # Convert to miles

#%% Data Processing Functions
def aggregate_demand(demand_df, level='none'):
    """
    Aggregate demand data at different levels
    
    Parameters:
    - level: 'none' (raw data), 'monthly' (by month), 
            'product_family' (by product family), or 'city' (by city)
    """
    if level == 'none':
        return demand_df
    
    demand_df = demand_df.copy()
    
    # Extract month number (assuming month is given as a number 1-12)
    if 'month' in demand_df.columns:
        try:
            demand_df['month'] = pd.to_numeric(demand_df['month'])
        except:
            # If conversion fails, assume it's already a month number
            pass
    
    if level == 'monthly':
        return demand_df.groupby(['StoreID', 'SKU', 'month'])['Demand'].mean().reset_index()
    elif level == 'product_family':
        # Merge with products to get family information
        demand_with_family = demand_df.merge(products_df[['SKU', 'Product Family']], on='SKU')
        return demand_with_family.groupby(['StoreID', 'Product Family', 'month'])['Demand'].sum().reset_index()
    elif level == 'city':
        # Merge with stores to get city information
        demand_with_city = demand_df.merge(stores_df[['StoreID', 'City']], on='StoreID')
        return demand_with_city.groupby(['City', 'SKU', 'month'])['Demand'].sum().reset_index()
    
    raise ValueError(f"Unknown aggregation level: {level}")

#%% Facility Selection
def select_facilities(facilities_df, mode='baseline'):
    """Select facilities based on different criteria"""
    if mode == 'baseline':
        # Use only Denver and Memphis
        selected = facilities_df[
            (facilities_df['Location'].str.contains('Denver')) | 
            (facilities_df['Location'].str.contains('Memphis'))
        ].copy()
    elif mode == 'all':
        selected = facilities_df.copy()
    elif mode == 'top_size':
        selected = facilities_df.nlargest(10, 'Size_SqFt').copy()
    elif mode == 'strategic':
        strategic_cities = ['Denver', 'Memphis', 'Atlanta', 'Dallas', 'Chicago']
        selected = facilities_df[
            facilities_df['Location'].str.contains('|'.join(strategic_cities))
        ].copy()
    else:
        raise ValueError(f"Unknown facility selection mode: {mode}")
    
    # Calculate derived fields
    selected['Monthly_Cost'] = (
        selected['Size_SqFt'] * 
        (selected['RentCost_SqFt'] + selected['UtilitiesOpsCost_SqFt']) / 12
    )
    selected['Pallet_Capacity'] = selected['Size_SqFt'] // PALLET_SPACE_SQFT
    
    return selected

#%% Transportation Rate Functions
def create_rate_model(rates_df, stores_df):
    """Create a regression model to estimate rates for unused lanes"""
    known_rates = []
    
    for _, row in rates_df.iterrows():
        origin = row['Origin'].split(',')[0]
        dest = row['Destination'].split(',')[0]
        
        try:
            origin_coords = stores_df[stores_df['City'] == origin][['Latitude', 'Longitude']].iloc[0]
            dest_coords = stores_df[stores_df['City'] == dest][['Latitude', 'Longitude']].iloc[0]
            
            distance = haversine_distance(
                origin_coords['Latitude'], origin_coords['Longitude'],
                dest_coords['Latitude'], dest_coords['Longitude']
            )
            
            known_rates.append({
                'distance': distance,
                'rate': row['Cost_FTL']
            })
        except IndexError:
            continue
    
    # Simple linear regression
    distances = np.array([r['distance'] for r in known_rates])
    rates = np.array([r['rate'] for r in known_rates])
    
    z = np.polyfit(distances, rates, 1)
    return np.poly1d(z)

def create_transportation_matrix(facilities_df, stores_df, rate_model):
    """Create a matrix of transportation rates between facilities and stores"""
    rates_matrix = {}
    
    for _, facility in facilities_df.iterrows():
        facility_loc = facility['Location'].split(',')[0]
        facility_match = stores_df[stores_df['City'] == facility_loc]
        
        if not facility_match.empty:
            facility_lat = facility_match['Latitude'].iloc[0]
            facility_lon = facility_match['Longitude'].iloc[0]
            
            for _, store in stores_df.iterrows():
                distance = haversine_distance(
                    facility_lat, facility_lon,
                    store['Latitude'], store['Longitude']
                )
                
                # Check if rate exists in rates_df, otherwise estimate
                origin_dest_pair = rates_df[
                    (rates_df['Origin'].str.contains(facility_loc)) & 
                    (rates_df['Destination'].str.contains(store['City']))
                ]
                
                if not origin_dest_pair.empty:
                    rate = origin_dest_pair['Cost_FTL'].iloc[0]
                else:
                    rate = rate_model(distance)
                
                rates_matrix[(facility['FacilityID'], store['StoreID'])] = rate
    
    return rates_matrix

#%% Optimization Model
def create_optimization_model(facilities_df, demand_df, transportation_rates, labor_cost_df):
    """Create and solve the supply chain optimization model"""
    
    print("Creating optimization model...")
    model = gp.Model("Supply Chain Optimization")
    
    # Sets
    facilities = facilities_df['FacilityID'].tolist()
    stores = stores_df['StoreID'].unique().tolist()
    products = products_df['SKU'].tolist()
    months = range(1, 13)
    
    print(f"Problem size:")
    print(f"- Facilities: {len(facilities)}")
    print(f"- Stores: {len(stores)}")
    print(f"- Products: {len(products)}")
    print(f"- Months: {len(list(months))}")
    
    # Decision Variables
    print("\nCreating decision variables...")
    ship = model.addVars(facilities, stores, products, months, vtype=GRB.INTEGER, name="ship")
    use_facility = model.addVars(facilities, vtype=GRB.BINARY, name="use_facility")
    workers = model.addVars(facilities, months, vtype=GRB.INTEGER, name="workers")
    ship_binary = model.addVars(facilities, stores, months, vtype=GRB.BINARY, name="ship_binary")
    print("Decision variables created")
    
    # Objective Function
    print("\nSetting objective function...")
    model.setObjective(
        # Facility costs
        gp.quicksum(use_facility[f] * facilities_df.loc[facilities_df['FacilityID'] == f, 'Monthly_Cost'].iloc[0] 
                    for f in facilities) +
        # Transportation costs
        gp.quicksum(ship[f,s,p,m] * transportation_rates.get((f,s), 0) / PALLETS_PER_TRUCK
                    for f in facilities for s in stores for p in products for m in months) +
        # Labor costs
        gp.quicksum(workers[f,m] * labor_cost_df.loc[
            labor_cost_df['Location'].str.contains(
                facilities_df.loc[facilities_df['FacilityID'] == f, 'Location'].iloc[0].split(',')[0]
            ), 'Local Labor Cost (USD/hour)'
        ].iloc[0] * WORK_HOURS_PER_DAY * WORK_DAYS_PER_MONTH
                    for f in facilities for m in months),
        GRB.MINIMIZE
    )
    print("Objective function set")
    
    # Add constraints
    print("\nAdding constraints...")
    
    # Demand satisfaction
    print("Adding demand constraints...")
    constraint_count = 0
    for s in stores:
        for p in products:
            for m in months:
                demand_val = demand_df[
                    (demand_df['StoreID'] == s) & 
                    (demand_df['SKU'] == p) &
                    (demand_df['month'] == m)
                ]['Demand'].sum()
                
                if demand_val > 0:  # Only add constraint if there is demand
                    model.addConstr(
                        gp.quicksum(ship[f,s,p,m] for f in facilities) >= demand_val,
                        f"Demand_{s}_{p}_{m}"
                    )
                    constraint_count += 1
                    if constraint_count % 10000 == 0:
                        print(f"Added {constraint_count} demand constraints...")
    print(f"Added {constraint_count} demand constraints")
    
    # Facility capacity
    print("\nAdding facility capacity constraints...")
    constraint_count = 0
    for f in facilities:
        for m in months:
            model.addConstr(
                gp.quicksum(ship[f,s,p,m] for s in stores for p in products) <= 
                facilities_df.loc[facilities_df['FacilityID'] == f, 'Size_SqFt'].iloc[0] // PALLET_SPACE_SQFT * use_facility[f],
                f"Capacity_{f}_{m}"
            )
            constraint_count += 1
    print(f"Added {constraint_count} facility capacity constraints")
    
    # Labor capacity
    print("\nAdding labor capacity constraints...")
    constraint_count = 0
    for f in facilities:
        for m in months:
            model.addConstr(
                gp.quicksum(ship[f,s,p,m] * PALLET_PROCESS_TIME for s in stores for p in products) <= 
                workers[f,m] * WORK_HOURS_PER_DAY * WORK_DAYS_PER_MONTH * EFFICIENCY_FACTOR,
                f"Labor_{f}_{m}"
            )
            constraint_count += 1
    print(f"Added {constraint_count} labor capacity constraints")
    
    # Monthly delivery constraint
    print("\nAdding monthly delivery constraints...")
    constraint_count = 0
    
    # Link ship_binary to ship variables
    for f in facilities:
        for s in stores:
            for m in months:
                # If any product is shipped, ship_binary must be 1
                model.addConstr(
                    gp.quicksum(ship[f,s,p,m] for p in products) <= 
                    ship_binary[f,s,m] * M,  
                    f"ShipBinary1_{f}_{s}_{m}"
                )
                # If ship_binary is 0, no products can be shipped
                model.addConstr(
                    gp.quicksum(ship[f,s,p,m] for p in products) >= 
                    ship_binary[f,s,m],
                    f"ShipBinary2_{f}_{s}_{m}"
                )
    
    # Only one facility can ship to a store in a month
    for s in stores:
        for m in months:
            model.addConstr(
                gp.quicksum(ship_binary[f,s,m] for f in facilities) <= 1,
                f"Monthly_Delivery_{s}_{m}"
            )
            constraint_count += 1
    print(f"Added {constraint_count} monthly delivery constraints")
    
    print("\nModel creation complete")
    print(f"Total constraints: {model.NumConstrs}")
    print(f"Total variables: {model.NumVars}")
    
    # Set some solver parameters to potentially speed up solution
    model.setParam('MIPGap', 0.05)  # Accept solutions within 5% of optimal
    model.setParam('TimeLimit', 3600)  # Set a time limit of 1 hour
    
    return model

#%% Visualization
def create_network_map(facilities_df, stores_df, model):
    """Create an interactive map of the network"""
    # Create base map
    center_lat = stores_df['Latitude'].mean()
    center_lon = stores_df['Longitude'].mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=4)
    
    # Add facilities
    for _, facility in facilities_df.iterrows():
        facility_loc = facility['Location'].split(',')[0]
        facility_match = stores_df[stores_df['City'] == facility_loc]
        
        if not facility_match.empty:
            folium.CircleMarker(
                location=[facility_match['Latitude'].iloc[0], facility_match['Longitude'].iloc[0]],
                radius=10,
                color='red',
                fill=True,
                popup=f"Facility: {facility['FacilityID']}"
            ).add_to(m)
    
    # Add stores
    for _, store in stores_df.iterrows():
        folium.CircleMarker(
            location=[store['Latitude'], store['Longitude']],
            radius=5,
            color='blue',
            fill=True,
            popup=f"Store: {store['StoreID']}"
        ).add_to(m)
    
    # Add flow lines (if model is solved)
    if model.Status == GRB.OPTIMAL:
        for f in facilities_df['FacilityID']:
            facility_loc = facilities_df.loc[facilities_df['FacilityID'] == f, 'Location'].iloc[0].split(',')[0]
            facility_coords = stores_df[stores_df['City'] == facility_loc][['Latitude', 'Longitude']].iloc[0]
            
            for s in stores_df['StoreID']:
                store_coords = stores_df.loc[stores_df['StoreID'] == s, ['Latitude', 'Longitude']].iloc[0]
                
                # Check if there's any flow on this lane
                total_flow = sum(
                    model.getVarByName(f"ship[{f},{s},{p},{m}]").x 
                    for p in products_df['SKU'] 
                    for m in range(1, 13)
                )
                
                if total_flow > 0:
                    folium.PolyLine(
                        locations=[[facility_coords['Latitude'], facility_coords['Longitude']],
                                [store_coords['Latitude'], store_coords['Longitude']]],
                        weight=1,
                        color='gray',
                        opacity=0.5
                    ).add_to(m)
    
    return m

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
    
    if TEST_MODE:
        print("\nRunning in test mode with reduced dataset...")
        # Convert month names to numbers
        month_map = {
            'January': 1, 'February': 2, 'March': 3, 'April': 4,
            'May': 5, 'June': 6, 'July': 7, 'August': 8,
            'September': 9, 'October': 10, 'November': 11, 'December': 12
        }
        demand_df['month'] = demand_df['month'].map(month_map)
        demand_df = demand_df[demand_df['month'] <= 3]
        
        # Take subset of stores (20%)
        store_sample = stores_df['StoreID'].sample(n=40, random_state=42)
        stores_df = stores_df[stores_df['StoreID'].isin(store_sample)]
        demand_df = demand_df[demand_df['StoreID'].isin(store_sample)]
        
        # Take subset of products (20%)
        product_sample = products_df['SKU'].sample(n=9, random_state=42)
        products_df = products_df[products_df['SKU'].isin(product_sample)]
        demand_df = demand_df[demand_df['SKU'].isin(product_sample)]
        
        print(f"Reduced dataset size:")
        print(f"- Months: 3")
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
    model.optimize()
    
    if model.Status == GRB.OPTIMAL:
        print("\nOptimal solution found!")
        print(f"Total Cost: ${model.ObjVal:,.2f}")
        
        print("\nSelected Facilities:")
        for f in selected_facilities['FacilityID']:
            if model.getVarByName(f"use_facility[{f}]").x > 0.5:
                print(f"- {f}: {selected_facilities.loc[selected_facilities['FacilityID'] == f, 'Location'].iloc[0]}")
                
        # Create and save network visualization
        print("\nCreating network visualization...")
        network_map = create_network_map(selected_facilities, stores_df, model)
        network_map.save("network_visualization.html")
        print("Network visualization saved as 'network_visualization.html'")
    else:
        print("\nNo optimal solution found.")
        print(f"Status: {model.Status}")

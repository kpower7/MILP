import pandas as pd
import numpy as np
from math import radians, sin, cos, sqrt, atan2
from collections import defaultdict

# Constants from the model
PALLET_SPACE_SQFT = 25  # Square feet per pallet (including aisles and maneuvering)
PALLET_PROCESS_TIME = 0.5  # Hours to process one pallet
WORK_HOURS_PER_DAY = 8
WORK_DAYS_PER_MONTH = 22
EFFICIENCY_FACTOR = 0.8
FTL_CAPACITY = 26  # Pallets per FTL truck
MAX_DISTANCE = 500  # Maximum reasonable distance in miles
MIN_FACILITY_SIZE = 5000  # Minimum reasonable facility size in sq ft
MAX_WORKERS_PER_FACILITY = 100
MAX_TRUCKS_PER_STORE = 30  # Maximum trucks per store per month

def load_data():
    """Load all data files and return as dict of dataframes"""
    data = {}
    data['demand'] = pd.read_csv('../data/demand.csv')
    data['facilities'] = pd.read_csv('../data/facilities.csv')
    data['labor_cost'] = pd.read_csv('../data/labor_cost.csv')
    data['products'] = pd.read_csv('../data/products.csv')
    data['stores'] = pd.read_csv('../data/stores.csv')
    return data

def aggregate_quarterly_demand(demand_df, products_df):
    """Aggregate demand by quarter and convert to pallets"""
    # Map SKUs to product families and SKUs/pallet
    sku_to_family = dict(zip(products_df['SKU'], products_df['Product Family']))
    sku_to_pallet = dict(zip(products_df['SKU'], products_df['SKUs/pallet']))
    
    # Add product family and convert to pallets
    demand_df['Product_Family'] = demand_df['SKU'].map(sku_to_family)
    demand_df['Pallets'] = demand_df['Demand'] / demand_df['SKU'].map(sku_to_pallet)
    
    # Convert month names to numbers
    month_map = {
        'January': 1, 'February': 2, 'March': 3, 'April': 4,
        'May': 5, 'June': 6, 'July': 7, 'August': 8,
        'September': 9, 'October': 10, 'November': 11, 'December': 12
    }
    demand_df['month_num'] = demand_df['month'].map(month_map)
    
    # Map months to quarters (1-3 -> Q1, 4-6 -> Q2, etc.)
    demand_df['Quarter'] = ((demand_df['month_num'] - 1) // 3) + 1
    
    # Aggregate by store, product family, and quarter
    quarterly_demand = demand_df.groupby(['StoreID', 'Product_Family', 'Quarter'])['Pallets'].sum().reset_index()
    return quarterly_demand

def analyze_total_capacity_vs_demand(data):
    """Check if total facility capacity can handle total demand"""
    # Calculate total facility capacity in pallets
    total_facility_sqft = data['facilities']['Size_SqFt'].sum()
    total_capacity_pallets = total_facility_sqft / PALLET_SPACE_SQFT
    
    # Calculate total quarterly demand in pallets
    quarterly_demand = aggregate_quarterly_demand(data['demand'], data['products'])
    total_demand_per_quarter = quarterly_demand.groupby('Quarter')['Pallets'].sum()
    
    print("\n=== Total Capacity vs Demand Analysis ===")
    print(f"Total facility capacity (pallets): {total_capacity_pallets:,.0f}")
    print("\nTotal demand by quarter (pallets):")
    feasible = True
    for quarter, demand in total_demand_per_quarter.items():
        print(f"Q{quarter}: {demand:,.0f} pallets")
        print(f"Capacity utilization: {(demand/total_capacity_pallets)*100:.1f}%")
        if demand > total_capacity_pallets:
            print("WARNING: Demand exceeds total capacity!")
            feasible = False
    return feasible, total_capacity_pallets, total_demand_per_quarter

def analyze_individual_facilities(data):
    """Analyze individual facility capacities and constraints"""
    print("\n=== Individual Facility Analysis ===")
    facilities_df = data['facilities'].copy()
    
    # Calculate capacity for each facility
    facilities_df['Capacity_Pallets'] = facilities_df['Size_SqFt'] / PALLET_SPACE_SQFT
    
    print("\nFacility capacity distribution:")
    print(f"Mean capacity: {facilities_df['Capacity_Pallets'].mean():,.0f} pallets")
    print(f"Min capacity: {facilities_df['Capacity_Pallets'].min():,.0f} pallets")
    print(f"Max capacity: {facilities_df['Capacity_Pallets'].max():,.0f} pallets")
    
    # Check for very small facilities
    small_facilities = facilities_df[facilities_df['Size_SqFt'] < MIN_FACILITY_SIZE]
    if not small_facilities.empty:
        print(f"\nWARNING: {len(small_facilities)} facilities smaller than {MIN_FACILITY_SIZE:,} sq ft:")
        for _, facility in small_facilities.iterrows():
            print(f"Facility {facility['FacilityID']}: {facility['Size_SqFt']:,.0f} sq ft ({facility['Capacity_Pallets']:.0f} pallets)")
        return False
    
    return True

def analyze_regional_capacity(data):
    """Analyze capacity vs demand by region"""
    print("\n=== Regional Capacity Analysis ===")
    
    # Map facilities and stores to regions (using state as proxy)
    facilities_df = data['facilities'].copy()
    stores_df = data['stores'].copy()
    
    # Extract state from location
    facilities_df['State'] = facilities_df['Location'].str.split(',').str[1].str.strip()
    
    # Calculate regional capacity
    regional_capacity = facilities_df.groupby('State')['Size_SqFt'].sum() / PALLET_SPACE_SQFT
    
    # Calculate regional demand
    quarterly_demand = aggregate_quarterly_demand(data['demand'], data['products'])
    store_state_map = dict(zip(stores_df['StoreID'], stores_df['State']))
    quarterly_demand['State'] = quarterly_demand['StoreID'].map(store_state_map)
    regional_demand = quarterly_demand.groupby(['State', 'Quarter'])['Pallets'].sum().reset_index()
    
    # Check each region
    feasible = True
    print("\nRegional capacity vs peak demand:")
    for state in regional_demand['State'].unique():
        state_capacity = regional_capacity.get(state, 0)
        state_peak_demand = regional_demand[regional_demand['State'] == state]['Pallets'].max()
        utilization = (state_peak_demand / state_capacity * 100) if state_capacity > 0 else float('inf')
        
        print(f"\n{state}:")
        print(f"Capacity: {state_capacity:,.0f} pallets")
        print(f"Peak demand: {state_peak_demand:,.0f} pallets")
        print(f"Peak utilization: {utilization:.1f}%")
        
        if utilization > 100:
            print("WARNING: Regional demand exceeds capacity!")
            feasible = False
    
    return feasible

def analyze_store_constraints(data):
    """Analyze store-level constraints"""
    print("\n=== Store-Level Analysis ===")
    
    # Get quarterly demand by store
    quarterly_demand = aggregate_quarterly_demand(data['demand'], data['products'])
    store_demand = quarterly_demand.groupby(['StoreID', 'Quarter'])['Pallets'].sum().reset_index()
    
    # Calculate monthly requirements
    store_demand['Monthly_Pallets'] = store_demand['Pallets'] / 3
    store_demand['Monthly_Trucks'] = np.ceil(store_demand['Monthly_Pallets'] / FTL_CAPACITY)
    store_demand['Daily_Trucks'] = np.ceil(store_demand['Monthly_Trucks'] / WORK_DAYS_PER_MONTH)
    
    print("\nStore delivery requirements:")
    print(f"Mean pallets per store per month: {store_demand['Monthly_Pallets'].mean():.1f}")
    print(f"Max pallets for any store-month: {store_demand['Monthly_Pallets'].max():.1f}")
    print(f"Mean trucks per store per month: {store_demand['Monthly_Trucks'].mean():.1f}")
    print(f"Max trucks for any store-month: {store_demand['Monthly_Trucks'].max():.1f}")
    print(f"Max trucks per day: {store_demand['Daily_Trucks'].max():.1f}")
    
    # Check for stores needing many trucks
    high_truck_stores = store_demand[store_demand['Monthly_Trucks'] > MAX_TRUCKS_PER_STORE]
    if not high_truck_stores.empty:
        print(f"\nWARNING: {len(high_truck_stores)} store-quarters need more than {MAX_TRUCKS_PER_STORE} trucks per month:")
        for _, row in high_truck_stores.iterrows():
            print(f"Store {row['StoreID']}: {row['Monthly_Trucks']:.0f} trucks in Q{row['Quarter']}")
        return False
    
    return True

def analyze_worker_requirements(data):
    """Analyze worker capacity constraints"""
    print("\n=== Worker Capacity Analysis ===")
    
    # Calculate total quarterly demand in pallets
    quarterly_demand = aggregate_quarterly_demand(data['demand'], data['products'])
    total_demand_per_quarter = quarterly_demand.groupby('Quarter')['Pallets'].sum()
    
    # Calculate hours needed per month
    monthly_hours_per_worker = WORK_HOURS_PER_DAY * WORK_DAYS_PER_MONTH * EFFICIENCY_FACTOR
    
    # Calculate facility-level requirements
    facilities_df = data['facilities'].copy()
    facilities_df['Capacity_Pallets'] = facilities_df['Size_SqFt'] / PALLET_SPACE_SQFT
    total_capacity = facilities_df['Capacity_Pallets'].sum()
    
    feasible = True
    print("\nWorker requirements by facility:")
    for _, facility in facilities_df.iterrows():
        # Estimate facility's share of demand based on capacity
        facility_share = facility['Capacity_Pallets'] / total_capacity
        
        for quarter, demand in total_demand_per_quarter.items():
            facility_demand = demand * facility_share
            monthly_pallets = facility_demand / 3
            monthly_hours = monthly_pallets * PALLET_PROCESS_TIME
            workers_needed = np.ceil(monthly_hours / monthly_hours_per_worker)
            
            if workers_needed > MAX_WORKERS_PER_FACILITY:
                print(f"\nWARNING: Facility {facility['FacilityID']} needs {workers_needed:.0f} workers in Q{quarter}")
                print(f"Monthly pallets: {monthly_pallets:.0f}")
                print(f"Monthly hours needed: {monthly_hours:.0f}")
                feasible = False
    
    return feasible

def analyze_transportation_feasibility(data):
    """Analyze transportation network feasibility"""
    print("\n=== Transportation Network Analysis ===")
    
    def haversine_distance(lat1, lon1, lat2, lon2):
        R = 3959.87433  # Earth's radius in miles
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * atan2(sqrt(a), sqrt(1-a))
        return R * c
    
    # Create location maps
    stores_df = data['stores']
    facilities_df = data['facilities']
    
    store_locs = dict(zip(stores_df['StoreID'], 
                         zip(stores_df['Latitude'], stores_df['Longitude'])))
    
    # Extract facility coordinates from stores list
    facility_locs = {}
    for _, facility in facilities_df.iterrows():
        city_state = facility['Location'].split(',')
        if len(city_state) == 2:
            city = city_state[0].strip()
            state = city_state[1].strip()
            facility_store = stores_df[
                (stores_df['City'] == city) & 
                (stores_df['State'] == state)
            ]
            if not facility_store.empty:
                facility_locs[facility['FacilityID']] = (
                    facility_store.iloc[0]['Latitude'],
                    facility_store.iloc[0]['Longitude']
                )
    
    # Check store coverage
    print("\nAnalyzing store coverage...")
    quarterly_demand = aggregate_quarterly_demand(data['demand'], data['products'])
    store_demand = quarterly_demand.groupby('StoreID')['Pallets'].sum()
    
    uncovered_demand = 0
    total_demand = store_demand.sum()
    uncovered_stores = []
    
    for store_id, demand in store_demand.items():
        if store_id not in store_locs:
            print(f"WARNING: No coordinates for store {store_id}")
            continue
            
        store_lat, store_lon = store_locs[store_id]
        min_distance = float('inf')
        
        # Find closest facility
        for facility_id, (facility_lat, facility_lon) in facility_locs.items():
            distance = haversine_distance(store_lat, store_lon, facility_lat, facility_lon)
            min_distance = min(min_distance, distance)
        
        if min_distance > MAX_DISTANCE:
            uncovered_stores.append((store_id, min_distance))
            uncovered_demand += demand
    
    print(f"\nTotal demand: {total_demand:,.0f} pallets")
    print(f"Uncovered demand: {uncovered_demand:,.0f} pallets ({uncovered_demand/total_demand*100:.1f}%)")
    
    if uncovered_stores:
        print("\nWARNING: Some stores are too far from any facility:")
        for store_id, distance in uncovered_stores:
            print(f"Store {store_id}: {distance:.0f} miles to nearest facility")
        return False
    
    return True

def main():
    """Run all analyses and return overall feasibility"""
    print("Loading data...")
    data = load_data()
    
    # Run all analyses
    capacity_feasible, total_capacity, total_demand = analyze_total_capacity_vs_demand(data)
    facility_feasible = analyze_individual_facilities(data)
    regional_feasible = analyze_regional_capacity(data)
    store_feasible = analyze_store_constraints(data)
    worker_feasible = analyze_worker_requirements(data)
    transport_feasible = analyze_transportation_feasibility(data)
    
    # Overall feasibility
    feasible = all([
        capacity_feasible, 
        facility_feasible,
        regional_feasible,
        store_feasible,
        worker_feasible,
        transport_feasible
    ])
    
    print("\n=== Overall Feasibility Analysis ===")
    print(f"Total Capacity Feasible: {capacity_feasible}")
    print(f"Facility Sizes Feasible: {facility_feasible}")
    print(f"Regional Balance Feasible: {regional_feasible}")
    print(f"Store Constraints Feasible: {store_feasible}")
    print(f"Worker Requirements Feasible: {worker_feasible}")
    print(f"Transportation Network Feasible: {transport_feasible}")
    print(f"\nOverall Feasible: {feasible}")
    
    if not feasible:
        print("\nSuggested fixes:")
        if not capacity_feasible:
            print("- Increase total facility capacity or reduce demand")
        if not facility_feasible:
            print("- Ensure minimum facility size of 5,000 sq ft")
        if not regional_feasible:
            print("- Add facilities in regions with capacity shortfall")
        if not store_feasible:
            print("- Allow more trucks per store or increase truck capacity")
        if not worker_feasible:
            print("- Allow more workers per facility or increase efficiency")
        if not transport_feasible:
            print("- Add facilities to cover distant stores")
    
    return feasible

if __name__ == "__main__":
    main()

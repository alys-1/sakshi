"""
Analyze POI ranges to determine proper normalization values
"""
import pandas as pd

pois_df = pd.read_csv('data/pois.csv')

print("="*80)
print("POI CATEGORY STATISTICS")
print("="*80)

# Define category aggregations
categories = {
    'RESIDENTIAL': ['RESIDENTIAL_ACCOMMODATION', 'HOTEL_MOTEL', 'HOLIDAY_RENTAL'],
    'PARK': ['PARK_RECREATION_AREA', 'CAMPING_GROUND'],
    'ENTERTAINMENT': ['ENTERTAINMENT', 'NIGHTLIFE', 'CINEMA', 'THEATER', 'CLUB_ASSOCIATION', 'AMUSEMENT_PARK', 'CASINO'],
    'RESTAURANT': ['RESTAURANT', 'CAFE_PUB', 'RESTAURANT_AREA'],
    'INDUSTRIAL': ['INDUSTRIAL_BUILDING', 'MANUFACTURING_FACILITY', 'PRIMARY_RESOURCE_UTILITY'],
    'TRANSPORT': ['TRANSPORT_AUTHORITY_VEHICLE_REGISTRATION', 'PORT_WAREHOUSE_FACILITY', 'PUBLIC_TRANSPORT_STOP', 'RAILWAY_STATION', 'FERRY_TERMINAL', 'AIRPORT'],
    'RETAIL': ['SHOP', 'SHOPPING_CENTER', 'MARKET', 'DEPARTMENT_STORE'],
    'OFFICE': ['COMPANY', 'BUSINESS_PARK', 'COMMERCIAL_BUILDING', 'GOVERNMENT_OFFICE']
}

for category, columns in categories.items():
    # Sum all columns in this category for each location
    existing_cols = [col for col in columns if col in pois_df.columns]
    if existing_cols:
        category_sum = pois_df[existing_cols].sum(axis=1)
        
        print(f"\n{category}:")
        print(f"  Columns: {', '.join(existing_cols)}")
        print(f"  Max: {category_sum.max():.0f}")
        print(f"  Mean: {category_sum.mean():.1f}")
        print(f"  Median: {category_sum.median():.1f}")
        print(f"  75th percentile: {category_sum.quantile(0.75):.1f}")
        print(f"  95th percentile: {category_sum.quantile(0.95):.1f}")
        
        # Show top 3 locations
        top_locations = pois_df.loc[category_sum.nlargest(3).index, 'location_name'].tolist()
        print(f"  Top 3: {', '.join(top_locations)}")

print("\n" + "="*80)
print("RECOMMENDED MAX VALUES FOR NORMALIZATION")
print("="*80)

for category, columns in categories.items():
    existing_cols = [col for col in columns if col in pois_df.columns]
    if existing_cols:
        category_sum = pois_df[existing_cols].sum(axis=1)
        recommended_max = max(10, category_sum.quantile(0.95))  # Use 95th percentile or 10, whichever is higher
        print(f"max_{category.lower()} = {int(recommended_max)}")
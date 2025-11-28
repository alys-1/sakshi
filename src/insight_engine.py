# """
# Enhanced insight generation module with comprehensive lifestyle recommendations.
# """

# import pandas as pd
# import numpy as np
# import joblib
# import logging
# from pathlib import Path

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)


# class InsightEngine:
#     """Generates comprehensive urban insights from POI data and traffic predictions."""
    
#     def __init__(self, poi_importance=None):
#         self.severity_mapping = {
#             0: 'LOW', 1: 'MODERATE', 2: 'HIGH', 
#             3: 'SEVERE', 4: 'CLOSED', -1: 'UNKNOWN'
#         }
#         self.poi_importance = poi_importance or {}  # ✅ Store learned importance
    
#     def identify_area_type(self, poi_data, traffic_stats):
#         """Use model-learned POI importance for scoring."""
        
#         # Calculate weighted scores
#         scores = {}
#         for category, normalized_value in poi_data.items():
#             weight = self.poi_importance.get(category, 0.1)
#             scores[category] = normalized_value * weight
        
#         # Get top categories
#         top_categories = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
        
#         logger.info(f"🔍 Top 3 influential POIs (model-learned):")
#         for cat, score in top_categories:
#             logger.info(f"   {cat}: {score:.4f} (weight: {self.poi_importance.get(cat, 0.1):.4f})")
        
#         # Traffic context
#         avg_congestion = traffic_stats.get('avg_congestion', 0)
#         evening_congestion = traffic_stats.get('evening_congestion', 0)
        
#         # ✅ FIX: Use dynamic threshold based on top score
#         dominant_category = top_categories[0][0] if top_categories else 'MIXED'
#         dominant_score = top_categories[0][1] if top_categories else 0
#         second_score = top_categories[1][1] if len(top_categories) > 1 else 0
        
#         # Calculate dominance ratio (how much stronger is #1 vs #2?)
#         dominance_ratio = dominant_score / second_score if second_score > 0 else 2.0
        
#         logger.info(f"   Dominant: {dominant_category} ({dominant_score:.4f})")
#         logger.info(f"   Dominance ratio: {dominance_ratio:.2f}")
        
#         # ✅ NEW: Adaptive thresholds
#         # If dominant category is clearly leading (>1.5x second place), use it
#         is_dominant = dominance_ratio > 1.5
        
#         # Residential classification
#         if dominant_category in ['RESIDENTIAL_ACCOMMODATION', 'HOTEL_MOTEL', 'RESIDENTIAL']:
#             if poi_data.get('PARK', 0) > 0.1 and avg_congestion < 0.5:
#                 return {
#                     'primary': 'Quiet Residential Zone',
#                     'sub_category': 'Family-Friendly',
#                     'vibe': '🌳 Peaceful & Green'
#                 }
#             return {
#                 'primary': 'Residential Zone',
#                 'sub_category': 'Primarily Residential',
#                 'vibe': '🏠 Calm & Settled'
#             }
        
#         # Entertainment/Restaurant classification
#         elif dominant_category in ['RESTAURANT', 'CAFE_PUB', 'ENTERTAINMENT', 'NIGHTLIFE']:
#             if evening_congestion > 0.7 or is_dominant:
#                 return {
#                     'primary': 'Hyper-Active Hub',
#                     'sub_category': 'Nightlife & Entertainment',
#                     'vibe': '🔥 Buzzing & Energetic'
#                 }
#             return {
#                 'primary': 'Entertainment Zone',
#                 'sub_category': 'Dining & Events',
#                 'vibe': '🎭 Lively & Social'
#             }
        
#         # Retail classification
#         elif dominant_category in ['SHOP', 'SHOPPING_CENTER', 'MARKET', 'RETAIL']:
#             return {
#                 'primary': 'Shopping District',
#                 'sub_category': 'Retail & Commerce',
#                 'vibe': '🛍️ Consumer Hub'
#             }
        
#         # ✅ OFFICE/Business classification (This should catch Hinjewadi!)
#         elif dominant_category in ['COMPANY', 'BUSINESS_PARK', 'COMMERCIAL_BUILDING', 'OFFICE']:
#             if is_dominant:  # Office clearly dominates
#                 return {
#                     'primary': 'Business District',
#                     'sub_category': 'IT Park / Corporate Hub',
#                     'vibe': '💼 Work-Focused'
#                 }
#             return {
#                 'primary': 'Commercial Zone',
#                 'sub_category': 'Mixed Commercial',
#                 'vibe': '🏢 Business Activities'
#             }
        
#         # Industrial classification
#         elif dominant_category in ['INDUSTRIAL_BUILDING', 'MANUFACTURING_FACILITY', 'INDUSTRIAL']:
#             return {
#                 'primary': 'Industrial Zone',
#                 'sub_category': 'Freight & Logistics',
#                 'vibe': '🏭 Commercial Operations'
#             }
        
#         # ✅ NEW: Check secondary indicators if no clear dominant
#         # Example: If OFFICE + RETAIL both high → Commercial Zone
#         office_score = scores.get('OFFICE', 0) + scores.get('COMPANY', 0)
#         retail_score = scores.get('RETAIL', 0) + scores.get('SHOP', 0)
#         residential_score = scores.get('RESIDENTIAL', 0)
#         restaurant_score = scores.get('RESTAURANT', 0)
        
#         # Multi-category scoring
#         if office_score > 0.005 and retail_score > 0.005:
#             return {
#                 'primary': 'Commercial Zone',
#                 'sub_category': 'Mixed Commercial',
#                 'vibe': '🏢 Business Hub'
#             }
        
#         if residential_score > 0.005 and retail_score > 0.005:
#             return {
#                 'primary': 'Balanced Neighborhood',
#                 'sub_category': 'Residential + Retail',
#                 'vibe': '🏘️ Community Living'
#             }
        
#         if restaurant_score > 0.005 and retail_score > 0.005:
#             return {
#                 'primary': 'Entertainment Zone',
#                 'sub_category': 'Dining & Shopping',
#                 'vibe': '🎭 Leisure District'
#             }
        
#         # Default fallback
#         return {
#             'primary': 'Mixed-Use Area',
#             'sub_category': 'General Urban',
#             'vibe': '🌆 Diverse Activities'
#         }
    
#     def generate_lifestyle_insights(self, zone_classification, poi_data, traffic_stats, hourly_forecast):
#         """
#         Generate comprehensive lifestyle recommendations.
#         """
#         zone_type = zone_classification['primary']
        
#         # Extract traffic patterns
#         morning_hours = [h for h in hourly_forecast if 6 <= h['hour'] < 12]
#         afternoon_hours = [h for h in hourly_forecast if 12 <= h['hour'] < 18]
#         evening_hours = [h for h in hourly_forecast if 18 <= h['hour'] < 22]
#         night_hours = [h for h in hourly_forecast if 22 <= h['hour'] or h['hour'] < 6]
        
#         morning_cong = np.mean([h['congestion_ratio'] for h in morning_hours])
#         afternoon_cong = np.mean([h['congestion_ratio'] for h in afternoon_hours])
#         evening_cong = np.mean([h['congestion_ratio'] for h in evening_hours])
#         night_cong = np.mean([h['congestion_ratio'] for h in night_hours])
        
#         high_severity_hours = [h['hour'] for h in hourly_forecast if h['severity'] in ['HIGH', 'SEVERE']]
        
#         insights = {
#             'best_for': [],
#             'avoid_if': [],
#             'ideal_times': [],
#             'activities': [],
#             'parking_difficulty': 'Unknown',
#             'walkability': 'Unknown',
#             'safety_score': 0,
#             'noise_level': 'Unknown'
#         }
        
#         # Zone-specific recommendations
#         if zone_type == 'Quiet Residential Zone':
#             insights.update({
#                 'best_for': [
#                     '👨‍👩‍👧‍👦 Families with children',
#                     '👴 Senior citizens',
#                     '🏃 Evening walks and jogging',
#                     '🧘 Peaceful living',
#                     '🐕 Pet-friendly walks'
#                 ],
#                 'avoid_if': [
#                     '❌ You need nightlife options',
#                     '❌ You want 24/7 dining',
#                     '❌ You prefer urban hustle'
#                 ],
#                 'ideal_times': [
#                     f'🌅 Morning walks: 6-9 AM (congestion: {morning_cong:.0%})',
#                     f'🌆 Evening strolls: 6-8 PM (congestion: {evening_cong:.0%})',
#                     '🌙 Night calm after 10 PM'
#                 ],
#                 'activities': [
#                     '🏞️ Park visits',
#                     '🚴 Cycling',
#                     '📚 Reading outdoors',
#                     '🎨 Community events'
#                 ],
#                 'parking_difficulty': 'Easy',
#                 'walkability': 'High',
#                 'safety_score': 8.5,
#                 'noise_level': 'Low'
#             })
        
#         elif zone_type == 'Hyper-Active Hub':
#             insights.update({
#                 'best_for': [
#                     '🎉 Nightlife enthusiasts',
#                     '🍽️ Food delivery partners',
#                     '🎭 Event organizers',
#                     '📸 Content creators',
#                     '🎵 Live music lovers'
#                 ],
#                 'avoid_if': [
#                     '❌ You prefer quiet evenings',
#                     '❌ You have early morning commitments',
#                     '❌ You need easy parking after 7 PM',
#                     '❌ You dislike crowds'
#                 ],
#                 'ideal_times': [
#                     f'🌅 Quiet mornings: 6-11 AM (congestion: {morning_cong:.0%})',
#                     f'🔥 Peak nightlife: 8 PM-1 AM (congestion: {evening_cong:.0%})',
#                     '⚠️ Avoid dinner rush: 7-9 PM' if evening_cong > 0.7 else '✅ Manageable evening traffic'
#                 ],
#                 'activities': [
#                     '🍸 Bar hopping',
#                     '🍕 Late-night dining',
#                     '🎤 Karaoke nights',
#                     '🎬 Movie premieres',
#                     '🛒 Late shopping'
#                 ],
#                 'parking_difficulty': 'Very Hard (post 7 PM)',
#                 'walkability': 'Medium',
#                 'safety_score': 7.0,
#                 'noise_level': 'High (evenings)'
#             })
        
#         elif 'Industrial' in zone_type:
#             insights.update({
#                 'best_for': [
#                     '🚚 Logistics operations',
#                     '🏭 Manufacturing',
#                     '📦 Warehouse storage',
#                     '🔧 Industrial services',
#                     '🚛 Freight companies'
#                 ],
#                 'avoid_if': [
#                     '❌ Residential needs',
#                     '❌ Retail shopping',
#                     '❌ Family outings',
#                     '❌ Leisure activities'
#                 ],
#                 'ideal_times': [
#                     f'⚠️ AVOID morning rush: 6-10 AM (congestion: {morning_cong:.0%})',
#                     f'✅ Afternoon access: 2-5 PM (congestion: {afternoon_cong:.0%})',
#                     '🌙 Calm post-8 PM'
#                 ],
#                 'activities': [
#                     '🏗️ Commercial operations',
#                     '🚚 Freight delivery',
#                     '🔨 Industrial work'
#                 ],
#                 'parking_difficulty': 'Easy (except morning rush)',
#                 'walkability': 'Low',
#                 'safety_score': 6.0,
#                 'noise_level': 'High (daytime)'
#             })
        
#         elif zone_type == 'Business District':
#             insights.update({
#                 'best_for': [
#                     '💼 Working professionals',
#                     '🏢 Corporate offices',
#                     '🤝 Business meetings',
#                     '☕ Co-working spaces',
#                     '🍱 Lunch spots'
#                 ],
#                 'avoid_if': [
#                     '❌ Weekend activities (ghost town)',
#                     '❌ Evening entertainment',
#                     '❌ Residential living'
#                 ],
#                 'ideal_times': [
#                     f'⚠️ Morning rush: 8-10 AM (congestion: {morning_cong:.0%})',
#                     f'✅ Lunch hours: 12-2 PM (congestion: {afternoon_cong:.0%})',
#                     f'⚠️ Evening exit: 5-8 PM (congestion: {evening_cong:.0%})'
#                 ],
#                 'activities': [
#                     '🍴 Business lunches',
#                     '☕ Coffee meetings',
#                     '🏋️ Office gyms',
#                     '📊 Conferences'
#                 ],
#                 'parking_difficulty': 'Hard (9 AM-6 PM)',
#                 'walkability': 'Medium',
#                 'safety_score': 8.0,
#                 'noise_level': 'Moderate (daytime only)'
#             })
        
#         elif zone_type == 'Balanced Neighborhood':
#             insights.update({
#                 'best_for': [
#                     '🏡 Families',
#                     '🏫 Parents with school kids',
#                     '🏥 Healthcare access',
#                     '🛒 Daily shopping',
#                     '🚶 Walkable errands'
#                 ],
#                 'avoid_if': [
#                     '❌ You want nightlife',
#                     '❌ You need industrial access'
#                 ],
#                 'ideal_times': [
#                     f'✅ Morning errands: 8-11 AM (congestion: {morning_cong:.0%})',
#                     f'🛒 Afternoon shopping: 2-5 PM (congestion: {afternoon_cong:.0%})',
#                     f'🌆 Calm evenings post-7 PM (congestion: {evening_cong:.0%})'
#                 ],
#                 'activities': [
#                     '🏫 School drop-offs',
#                     '🛒 Grocery shopping',
#                     '🏥 Medical visits',
#                     '🍽️ Family dining',
#                     '⚽ Local parks'
#                 ],
#                 'parking_difficulty': 'Moderate',
#                 'walkability': 'High',
#                 'safety_score': 8.5,
#                 'noise_level': 'Low-Moderate'
#             })
        
#         elif zone_type == 'Shopping District':
#             insights.update({
#                 'best_for': [
#                     '🛍️ Shoppers',
#                     '👗 Fashion enthusiasts',
#                     '🍽️ Food courts',
#                     '🎁 Gift shopping',
#                     '👨‍👩‍👧 Weekend family outings'
#                 ],
#                 'avoid_if': [
#                     '❌ Weekends (very crowded)',
#                     '❌ Sale seasons',
#                     '❌ Festival shopping days'
#                 ],
#                 'ideal_times': [
#                     f'✅ Weekday mornings: 10 AM-12 PM (congestion: {morning_cong:.0%})',
#                     f'⚠️ Afternoon crowds: 2-6 PM (congestion: {afternoon_cong:.0%})',
#                     '🌙 Late evening: post-8 PM (shops closing)'
#                 ],
#                 'activities': [
#                     '🛒 Retail therapy',
#                     '🍕 Food court dining',
#                     '🎬 Multiplex movies',
#                     '☕ Café hopping'
#                 ],
#                 'parking_difficulty': 'Hard (weekends)',
#                 'walkability': 'Medium',
#                 'safety_score': 7.5,
#                 'noise_level': 'Moderate-High'
#             })
        
#         else:  # Mixed-Use, Residential, Commercial, Entertainment
#             insights.update({
#                 'best_for': [f'🏙️ {zone_type} activities'],
#                 'ideal_times': [
#                     f'Morning: {morning_cong:.0%} congestion',
#                     f'Afternoon: {afternoon_cong:.0%} congestion',
#                     f'Evening: {evening_cong:.0%} congestion'
#                 ],
#                 'parking_difficulty': 'Moderate',
#                 'walkability': 'Medium',
#                 'safety_score': 7.0,
#                 'noise_level': 'Moderate'
#             })
        
#         return insights
    
#     def calculate_comprehensive_scores(self, poi_data, traffic_stats):
#         """
#         Calculate lifestyle scores from POI data and traffic patterns.
#         All scores are on a 0-10 scale.
#         """
        
#         # Extract raw POI counts
#         park_count = poi_data.get('park', 0)
#         restaurant_count = poi_data.get('restaurant', 0)
#         retail_count = poi_data.get('retail', 0)
#         entertainment_count = poi_data.get('entertainment', 0)
#         office_count = poi_data.get('office', 0)
#         residential_count = poi_data.get('residential', 0)
#         healthcare_count = poi_data.get('healthcare', 0)
#         education_count = poi_data.get('education', 0)
        
#         # Traffic factors
#         avg_congestion = traffic_stats['avg_congestion']
#         traffic_factor = 1 - avg_congestion  # Lower congestion = better
        
#         # ===== WALKABILITY SCORE (0-10) =====
#         # Normalize counts (use realistic thresholds)
#         park_norm = min(1.0, park_count / 5)          # 5+ parks = perfect
#         restaurant_norm = min(1.0, restaurant_count / 20)  # 20+ restaurants = perfect
#         retail_norm = min(1.0, retail_count / 30)     # 30+ retail = perfect
        
#         walkability_score = (
#             park_norm * 0.3 +           # Parks are most important
#             restaurant_norm * 0.2 +      # Dining options
#             retail_norm * 0.15 +         # Shopping accessibility
#             traffic_factor * 0.35        # Safe crossing
#         ) * 10
        
#         walkability_score = round(max(0.0, min(10.0, walkability_score)), 1)
        
#         # ===== NIGHTLIFE SCORE (0-10) =====
#         entertainment_norm = min(1.0, entertainment_count / 10)
#         restaurant_evening_norm = min(1.0, restaurant_count / 15)
        
#         nightlife_score = (
#             entertainment_norm * 0.6 +
#             restaurant_evening_norm * 0.4
#         ) * 10
        
#         nightlife_score = round(max(0.0, min(10.0, nightlife_score)), 1)
        
#         # ===== PARKING EASE SCORE (0-10) =====
#         # Inverse of congestion
#         parking_ease_score = round(traffic_factor * 10, 1)
#         parking_ease_score = max(0.0, min(10.0, parking_ease_score))
        
#         # ===== QUIET SCORE (0-10) =====
#         # Inverse of activity
#         activity_level = (office_count + retail_count + entertainment_count) / 50
#         quiet_score = round((1 - min(1.0, activity_level)) * 10, 1)
        
#         # ===== COMMUTE FRIENDLINESS (0-10) =====
#         commute_score = round(traffic_factor * 10, 1)
        
#         # ===== DINING OPTIONS (0-10) =====
#         dining_score = round(min(10.0, restaurant_count / 2), 1)  # 20 restaurants = 10/10
        
#         # ===== SHOPPING SCORE (0-10) =====
#         shopping_score = round(min(10.0, retail_count / 5), 1)  # 50 retail = 10/10
        
#         # ===== HEALTHCARE ACCESS (0-10) =====
#         healthcare_score = round(min(10.0, healthcare_count * 2), 1)  # 5 hospitals = 10/10
        
#         # ===== EDUCATION ACCESS (0-10) =====
#         education_score = round(min(10.0, education_count * 2), 1)  # 5 schools = 10/10
        
#         # ===== FAMILY FRIENDLINESS (0-10) =====
#         family_score = (
#             min(1.0, park_count / 3) * 0.3 +
#             min(1.0, education_count / 3) * 0.3 +
#             min(1.0, healthcare_count / 3) * 0.2 +
#             traffic_factor * 0.2
#         ) * 10
#         family_score = round(max(0.0, min(10.0, family_score)), 1)
        
#         # ===== BUSINESS SUITABILITY (0-10) =====
#         business_score = round(min(10.0, office_count / 5), 1)  # 50 offices = 10/10
        
#         return {
#             'quiet_score': quiet_score,
#             'nightlife_score': nightlife_score,
#             'walkability_score': walkability_score,
#             'parking_ease_score': parking_ease_score,
#             'commute_friendliness': commute_score,
#             'dining_options': dining_score,
#             'shopping_score': shopping_score,
#             'healthcare_access': healthcare_score,
#             'education_access': education_score,
#             'family_friendliness': family_score,
#             'business_suitability': business_score
#         }
    
#     def generate_summary(self, hourly_forecast, zone_classification, scores):
#         """Generate natural language summary."""
#         zone_type = zone_classification['primary']
        
#         # Analyze traffic patterns
#         morning_hours = [h for h in hourly_forecast if 6 <= h['hour'] < 12]
#         evening_hours = [h for h in hourly_forecast if 18 <= h['hour'] < 22]
        
#         morning_avg_cong = np.mean([h.get('congestion_ratio', 0) for h in morning_hours])
#         evening_avg_cong = np.mean([h.get('congestion_ratio', 0) for h in evening_hours])
        
#         # Count severity distribution
#         severity_counts = {}
#         for h in hourly_forecast:
#             sev = h.get('severity', 'LOW')
#             severity_counts[sev] = severity_counts.get(sev, 0) + 1
        
#         high_traffic_hours = severity_counts.get('HIGH', 0) + severity_counts.get('SEVERE', 0)
        
#         summaries = {
#             'Quiet Residential Zone': (
#                 f"🌳 This peaceful residential area maintains low traffic throughout the day. "
#                 f"Morning: {morning_avg_cong:.0%}, Evening: {evening_avg_cong:.0%}. "
#                 f"Ideal for families seeking tranquility."
#             ),
#             'Residential Zone': (
#                 f"🏠 This residential area has {high_traffic_hours} hours of increased activity. "
#                 f"Average congestion: {(morning_avg_cong + evening_avg_cong)/2:.0%}. Generally calm."
#             ),
#             'Mixed-Use Residential': (
#                 f"🏡 Mixed-use area combining homes with local businesses. "
#                 f"Morning: {morning_avg_cong:.0%}, Evening: {evening_avg_cong:.0%}. "
#                 f"Good balance of amenities."
#             ),
#             'Business District': (
#                 f"💼 Office-heavy district with rush hour peaks. "
#                 f"Morning: {morning_avg_cong:.0%}, Evening: {evening_avg_cong:.0%}. "
#                 f"{high_traffic_hours}h of high traffic during commute."
#             ),
#             'Commercial Zone': (
#                 f"🏢 Commercial area with consistent business activity. "
#                 f"Average congestion: {(morning_avg_cong + evening_avg_cong)/2:.0%}."
#             ),
#             'Shopping District': (
#                 f"🛍️ Retail-focused area peaking during afternoons. "
#                 f"{high_traffic_hours} busy hours. Evening: {evening_avg_cong:.0%}."
#             ),
#             'Entertainment Zone': (
#                 f"🎭 Entertainment area with {high_traffic_hours} busy evening hours. "
#                 f"Evening congestion: {evening_avg_cong:.0%}. Arrive early!"
#             ),
#             'Hyper-Active Hub': (
#                 f"🔥 Hyper-active hub with {high_traffic_hours}h of heavy traffic. "
#                 f"Evening peak: {evening_avg_cong:.0%}. Nightlife hotspot - parking very limited post-7PM."
#             ),
#             'Active Industrial Zone': (
#                 f"🏭 Industrial zone with heavy freight. {high_traffic_hours} busy hours. "
#                 f"Morning peak: {morning_avg_cong:.0%}. Avoid 6-10 AM."
#             ),
#             'Industrial Zone': (
#                 f"🏭 Industrial area with commercial vehicle activity. "
#                 f"Average: {(morning_avg_cong + evening_avg_cong)/2:.0%}. Limited amenities."
#             ),
#             'Balanced Neighborhood': (
#                 f"🏘️ Balanced area with residential, retail, and offices. "
#                 f"Morning: {morning_avg_cong:.0%}, Evening: {evening_avg_cong:.0%}. Good walkability."
#             ),
#             'Mixed-Use Area': (
#                 f"🌆 Mixed-use area with {high_traffic_hours}h increased traffic. "
#                 f"Overall: {(morning_avg_cong + evening_avg_cong)/2:.0%}."
#             )
#         }
        
#         return summaries.get(zone_type, f"This {zone_type} has moderate urban activity.")
    
#     def generate_insights(self, location_name, pois_df, hourly_forecast):
#         """Generate COMPREHENSIVE insights for a location."""
#         logger.info(f"🎯 Generating comprehensive insights for {location_name}...")
        
#         location_pois = pois_df[pois_df['location_name'] == location_name]
#         if len(location_pois) == 0:
#             raise ValueError(f"Location '{location_name}' not found in POI dataset")
        
#         poi_data = location_pois.iloc[0].to_dict()
        
#         # Compute traffic statistics
#         morning_hours = [h for h in hourly_forecast if 6 <= h['hour'] < 12]
#         evening_hours = [h for h in hourly_forecast if 18 <= h['hour'] < 22]
        
#         avg_congestion = np.mean([h.get('congestion_ratio', 0) for h in hourly_forecast])
#         avg_speed_reduction = np.mean([h.get('speed_reduction', 0) for h in hourly_forecast])
#         morning_congestion = np.mean([h.get('congestion_ratio', 0) for h in morning_hours]) if morning_hours else avg_congestion
#         evening_congestion = np.mean([h.get('congestion_ratio', 0) for h in evening_hours]) if evening_hours else avg_congestion
        
#         traffic_stats = {
#             'avg_congestion': avg_congestion,
#             'avg_speed_reduction': avg_speed_reduction,
#             'morning_congestion': morning_congestion,
#             'evening_congestion': evening_congestion
#         }
        
#         # Safe POI value extraction
#         def safe_get(col_name, default=0):
#             val = poi_data.get(col_name, default)
#             return float(val) if pd.notna(val) else default
        
#         # Aggregate POI categories (with HEALTHCARE and EDUCATION)
#         residential = (safe_get('RESIDENTIAL_ACCOMMODATION') + safe_get('HOTEL_MOTEL') + safe_get('HOLIDAY_RENTAL'))
#         park = (safe_get('PARK_RECREATION_AREA') + safe_get('CAMPING_GROUND'))
#         entertainment = (safe_get('ENTERTAINMENT') + safe_get('NIGHTLIFE') + safe_get('CINEMA') + 
#                         safe_get('THEATER') + safe_get('CLUB_ASSOCIATION') + safe_get('AMUSEMENT_PARK'))
#         restaurant = (safe_get('RESTAURANT') + safe_get('CAFE_PUB') + safe_get('RESTAURANT_AREA'))
#         industrial = (safe_get('INDUSTRIAL_BUILDING') + safe_get('MANUFACTURING_FACILITY'))
#         transport = (safe_get('PUBLIC_TRANSPORT_STOP') + safe_get('RAILWAY_STATION') + safe_get('FERRY_TERMINAL'))
#         retail = (safe_get('SHOP') + safe_get('SHOPPING_CENTER') + safe_get('MARKET'))
#         office = (safe_get('COMPANY') + safe_get('BUSINESS_PARK') + safe_get('COMMERCIAL_BUILDING'))
#         healthcare = (safe_get('HOSPITAL_POLYCLINIC') + safe_get('DOCTOR') + safe_get('PHARMACY'))
#         education = (safe_get('SCHOOL') + safe_get('COLLEGE_UNIVERSITY') + safe_get('LIBRARY'))
        
#         # Normalize
#         max_vals = {'RESIDENTIAL': 80, 'PARK': 20, 'ENTERTAINMENT': 30, 'RESTAURANT': 100,
#                    'INDUSTRIAL': 15, 'TRANSPORT': 30, 'RETAIL': 150, 'OFFICE': 60,
#                    'HEALTHCARE': 40, 'EDUCATION': 30}
        
#         poi_normalized = {
#             'RESIDENTIAL': min(1.0, residential / max_vals['RESIDENTIAL']),
#             'PARK': min(1.0, park / max_vals['PARK']),
#             'ENTERTAINMENT': min(1.0, entertainment / max_vals['ENTERTAINMENT']),
#             'RESTAURANT': min(1.0, restaurant / max_vals['RESTAURANT']),
#             'INDUSTRIAL': min(1.0, industrial / max_vals['INDUSTRIAL']),
#             'TRANSPORT': min(1.0, transport / max_vals['TRANSPORT']),
#             'RETAIL': min(1.0, retail / max_vals['RETAIL']),
#             'OFFICE': min(1.0, office / max_vals['OFFICE']),
#             'HEALTHCARE': min(1.0, healthcare / max_vals['HEALTHCARE']),
#             'EDUCATION': min(1.0, education / max_vals['EDUCATION'])
#         }
        
#         # Generate all insights
#         zone_classification = self.identify_area_type(poi_normalized, traffic_stats)
#         lifestyle_insights = self.generate_lifestyle_insights(zone_classification, poi_normalized, traffic_stats, hourly_forecast)
#         comprehensive_scores = self.calculate_comprehensive_scores(poi_normalized, traffic_stats)
#         summary = self.generate_summary(hourly_forecast, zone_classification, comprehensive_scores)
        
#         logger.info(f"✅ Classification: {zone_classification['primary']} ({zone_classification['vibe']})")
        
#         return {
#             'zone_classification': zone_classification,
#             'summary': summary,
#             'lifestyle_insights': lifestyle_insights,
#             'scores': {k: round(v, 1) for k, v in comprehensive_scores.items()},
#             'poi_breakdown': {
#                 'residential': int(residential),
#                 'park': int(park),
#                 'entertainment': int(entertainment),
#                 'restaurant': int(restaurant),
#                 'industrial': int(industrial),
#                 'transport': int(transport),
#                 'retail': int(retail),
#                 'office': int(office),
#                 'healthcare': int(healthcare),
#                 'education': int(education)
#             },
#             'traffic_stats': {
#                 'avg_congestion': round(avg_congestion, 3),
#                 'morning_congestion': round(morning_congestion, 3),
#                 'evening_congestion': round(evening_congestion, 3),
#                 'avg_speed_reduction': round(avg_speed_reduction, 2)
#             }
#         }
    
#     def save_insight_engine(self, filepath='models/insight_scoring.pkl'):
#         """Save insight engine configuration."""
#         Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
#         insight_data = {
#             'severity_mapping': self.severity_mapping,
#             'version': '3.0.0'  # Updated version
#         }
#         joblib.dump(insight_data, filepath)
#         logger.info(f"✅ Insight engine saved to: {filepath}")
    
#     def load_insight_engine(self, filepath='models/insight_scoring.pkl'):
#         """Load insight engine configuration."""
#         if not Path(filepath).exists():
#             logger.warning(f"Insight engine file not found at {filepath}, using defaults")
#             return
        
#         insight_data = joblib.load(filepath)
#         self.severity_mapping = insight_data.get('severity_mapping', self.severity_mapping)
#         logger.info(f"✅ Insight engine loaded from: {filepath}")



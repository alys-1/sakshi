"""
Enhanced insight generation module with comprehensive lifestyle recommendations.
Uses KNN-based traffic predictions.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InsightEngine:
    """Generates comprehensive urban insights from POI data and traffic predictions."""
    
    def __init__(self, poi_importance=None):
        """
        Initialize insight engine.
        
        Args:
            poi_importance: Optional dict of POI category importance scores
        """
        self.poi_importance = poi_importance or {}
        
        # Default category weights for scoring
        self.category_weights = {
            'walkability': {
                'PARK': 0.3, 'PEDESTRIAN_SUBWAY': 0.2, 'PUBLIC_TRANSPORT_STOP': 0.2,
                'SHOP': 0.15, 'RESTAURANT': 0.15
            },
            'liveability': {
                'HOSPITAL_POLYCLINIC': 0.2, 'SCHOOL': 0.2, 'SHOP': 0.2,
                'PARK': 0.15, 'RESTAURANT': 0.15, 'PUBLIC_TRANSPORT_STOP': 0.1
            },
            'business': {
                'COMPANY': 0.3, 'BUSINESS_PARK': 0.3, 'BANK': 0.2,
                'RESTAURANT': 0.1, 'PUBLIC_TRANSPORT_STOP': 0.1
            }
        }
    
    def identify_area_type(self, poi_data, traffic_stats):
        """
        Identify the primary area type based on POI distribution.
        
        Args:
            poi_data: Dict of POI category counts
            traffic_stats: Traffic statistics from similar locations
            
        Returns:
            dict: Area classification with zone info
        """
        # Calculate category scores
        residential = poi_data.get('RESIDENTIAL_ACCOMMODATION', 0) + poi_data.get('IMPORTANT_TOURIST_ATTRACTION', 0)
        commercial = poi_data.get('SHOP', 0) + poi_data.get('SHOPPING_CENTER', 0) + poi_data.get('RESTAURANT', 0)
        business = poi_data.get('COMPANY', 0) + poi_data.get('BUSINESS_PARK', 0) + poi_data.get('BANK', 0)
        industrial = poi_data.get('INDUSTRIAL_BUILDING', 0) + poi_data.get('MANUFACTURING_FACILITY', 0)
        transport = poi_data.get('PUBLIC_TRANSPORT_STOP', 0) + poi_data.get('RAILWAY_STATION', 0)
        
        # Determine primary zone
        scores = {
            'residential': residential,
            'commercial': commercial,
            'business': business,
            'industrial': industrial,
            'transport_hub': transport
        }
        
        primary = max(scores, key=scores.get)
        
        # Generate vibe and subcategory
        zone_info = {
            'primary': primary.replace('_', ' ').title(),
            'sub_category': self._get_subcategory(primary, poi_data),
            'vibe': self._generate_vibe(primary, scores, traffic_stats)
        }
        
        return zone_info
    
    def _get_subcategory(self, primary, poi_data):
        """Get detailed subcategory based on primary zone type."""
        if primary == 'residential':
            if poi_data.get('PARK', 0) > 5:
                return 'Family-Friendly Suburb'
            elif poi_data.get('RESTAURANT', 0) > 10:
                return 'Vibrant Residential'
            else:
                return 'Quiet Residential'
        
        elif primary == 'commercial':
            if poi_data.get('SHOPPING_CENTER', 0) > 0:
                return 'Major Shopping District'
            elif poi_data.get('RESTAURANT', 0) > 15:
                return 'Entertainment & Dining Hub'
            else:
                return 'Local Commercial Area'
        
        elif primary == 'business':
            if poi_data.get('BUSINESS_PARK', 0) > 0:
                return 'Corporate Business Park'
            else:
                return 'Business District'
        
        elif primary == 'industrial':
            return 'Industrial Zone'
        
        elif primary == 'transport_hub':
            return 'Transit Junction'
        
        return 'Mixed Use Area'
    
    def _generate_vibe(self, primary, scores, traffic_stats):
        """Generate descriptive vibe text."""
        vibes = {
            'residential': "🏡 A peaceful residential area with a calm, community-focused atmosphere.",
            'commercial': "🛍️ A bustling commercial zone filled with shops, restaurants, and entertainment.",
            'business': "💼 A professional business district with offices and corporate facilities.",
            'industrial': "🏭 An industrial area focused on manufacturing and logistics.",
            'transport_hub': "🚉 A major transportation hub connecting multiple transit routes."
        }
        
        return vibes.get(primary, "🌆 A diverse urban area with mixed characteristics.")
    
    def generate_lifestyle_insights(self, zone_classification, poi_data, traffic_stats, city_traffic_df):
        """
        Generate comprehensive lifestyle insights.
        
        Args:
            zone_classification: Area zone info
            poi_data: POI category counts
            traffic_stats: Traffic statistics
            city_traffic_df: DataFrame of similar locations
            
        Returns:
            dict: Lifestyle recommendations and insights
        """
        insights = {
            'best_for': [],
            'ideal_times': [],
            'avoid_times': [],
            'recommendations': []
        }
        
        # Analyze based on zone type
        primary = zone_classification['primary'].lower()
        
        if 'residential' in primary:
            insights['best_for'] = [
                "Family living and quiet neighborhoods",
                "Evening walks and outdoor activities",
                "Local community gatherings"
            ]
            insights['ideal_times'] = [
                "Early morning (6-9 AM) for peaceful walks",
                "Evening (6-8 PM) for community activities"
            ]
            insights['recommendations'] = [
                "Great for families seeking calm environment",
                "Limited nightlife and entertainment options"
            ]
        
        elif 'commercial' in primary:
            insights['best_for'] = [
                "Shopping and retail therapy",
                "Dining and entertainment",
                "Social gatherings and events"
            ]
            insights['ideal_times'] = [
                "Weekdays (10 AM-4 PM) to avoid crowds",
                "Weekends for full experience"
            ]
            insights['avoid_times'] = [
                "Peak hours (12-2 PM, 6-9 PM) - very crowded"
            ]
            insights['recommendations'] = [
                "Excellent dining and shopping options",
                "Can get very crowded during peak times",
                "Limited parking availability"
            ]
        
        elif 'business' in primary:
            insights['best_for'] = [
                "Professional meetings and conferences",
                "Corporate events",
                "Business networking"
            ]
            insights['ideal_times'] = [
                "Weekdays (9 AM-6 PM) for business activities",
                "Lunch hours (12-2 PM) for networking"
            ]
            insights['avoid_times'] = [
                "Early morning rush (7-9 AM)",
                "Evening rush (5-7 PM)"
            ]
            insights['recommendations'] = [
                "Professional environment with good amenities",
                "Heavy traffic during office hours",
                "Limited weekend activity"
            ]
        
        # Add traffic-specific insights
        avg_severity = city_traffic_df['new_severity_logical'].mean() if 'new_severity_logical' in city_traffic_df.columns else 1
        
        if avg_severity < 1.5:
            insights['recommendations'].append("✅ Generally smooth traffic flow")
        elif avg_severity < 2.5:
            insights['recommendations'].append("⚠️ Moderate traffic during peak hours")
        else:
            insights['recommendations'].append("🚨 Heavy traffic expected - plan ahead")
        
        return insights
    
    def calculate_comprehensive_scores(self, poi_counts, city_traffic_df):
        """
        Calculate comprehensive scores for the area.
        
        Args:
            poi_counts: POI category counts
            city_traffic_df: Traffic data from similar locations
            
        Returns:
            dict: Scores for various aspects (0-10 scale)
        """
        scores = {}
        
        # Walkability Score
        walkability_pois = ['PARK', 'PEDESTRIAN_SUBWAY', 'PUBLIC_TRANSPORT_STOP', 'SHOP']
        walkability = sum(poi_counts.get(poi, 0) for poi in walkability_pois)
        scores['walkability_score'] = min(10, walkability / 3)
        
        # Liveability Score
        liveability_pois = ['HOSPITAL_POLYCLINIC', 'SCHOOL', 'SHOP', 'PARK', 'RESTAURANT']
        liveability = sum(poi_counts.get(poi, 0) for poi in liveability_pois)
        scores['liveability_score'] = min(10, liveability / 5)
        
        # Business Friendliness Score
        business_pois = ['COMPANY', 'BUSINESS_PARK', 'BANK', 'RESTAURANT']
        business = sum(poi_counts.get(poi, 0) for poi in business_pois)
        scores['business_score'] = min(10, business / 3)
        
        # Safety Score (inverse of traffic severity)
        avg_severity = city_traffic_df['new_severity_logical'].mean() if 'new_severity_logical' in city_traffic_df.columns else 2
        scores['safety_score'] = max(0, 10 - (avg_severity * 2.5))
        
        # Convenience Score
        convenience_pois = ['SHOP', 'RESTAURANT', 'PUBLIC_TRANSPORT_STOP', 'BANK', 'HOSPITAL_POLYCLINIC']
        convenience = sum(poi_counts.get(poi, 0) for poi in convenience_pois)
        scores['convenience_score'] = min(10, convenience / 5)
        
        return scores
    
    def generate_summary(self, city_traffic_df, zone_classification):
        """Generate a concise summary of the area."""
        avg_severity = city_traffic_df['new_severity_logical'].mean() if 'new_severity_logical' in city_traffic_df.columns else 2
        
        traffic_desc = "light traffic" if avg_severity < 1.5 else "moderate traffic" if avg_severity < 2.5 else "heavy traffic"
        
        zone = zone_classification['primary']
        subcat = zone_classification['sub_category']
        
        summary = f"This is a {zone.lower()} area ({subcat}) with {traffic_desc}. "
        
        return summary
    
    def generate_insights(self, location_name, poi_counts, city_traffic_df):
        """
        Generate complete insights for a location.
        
        Args:
            location_name: Name of the location
            poi_counts: Dictionary of POI category counts
            city_traffic_df: Traffic data from similar locations
            
        Returns:
            dict: Complete insights including zone, lifestyle, and scores
        """
        # Get traffic statistics
        traffic_stats = {
            'avg_severity': city_traffic_df['new_severity_logical'].mean() if 'new_severity_logical' in city_traffic_df.columns else 2,
            'locations_count': len(city_traffic_df)
        }
        
        # Identify area type
        zone_classification = self.identify_area_type(poi_counts, traffic_stats)
        
        # Generate lifestyle insights
        lifestyle_insights = self.generate_lifestyle_insights(
            zone_classification, poi_counts, traffic_stats, city_traffic_df
        )
        
        # Calculate scores
        scores = self.calculate_comprehensive_scores(poi_counts, city_traffic_df)
        
        # Generate summary
        summary = self.generate_summary(city_traffic_df, zone_classification)
        
        return {
            'zone_classification': zone_classification,
            'lifestyle_insights': lifestyle_insights,
            'scores': scores,
            'summary': summary
        }


# For testing
if __name__ == "__main__":
    # Test with sample data
    poi_counts = {
        'SHOP': 15,
        'RESTAURANT': 20,
        'PARK': 5,
        'PUBLIC_TRANSPORT_STOP': 10,
        'HOSPITAL_POLYCLINIC': 2
    }
    
    # Mock traffic data
    city_traffic_df = pd.DataFrame({
        'location_name': ['Location A', 'Location B'],
        'new_severity_logical': [1.5, 2.0]
    })
    
    engine = InsightEngine()
    insights = engine.generate_insights('Test Location', poi_counts, city_traffic_df)
    
    print("Zone:", insights['zone_classification'])
    print("Summary:", insights['summary'])
    print("Scores:", insights['scores'])

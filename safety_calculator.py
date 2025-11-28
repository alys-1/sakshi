import math
import json
from typing import List, Tuple, Dict
from safety_models import DangerZone, RoutePoint


class SafetyCalculator:
    """Calculate safety metrics for routes"""
    
    def __init__(self, data_file: str = "safety_data.json"):
        """Initialize with danger zone data"""
        self.danger_zones = []
        self.safe_zones = []
        self.load_data(data_file)
    
    def load_data(self, data_file: str):
        """Load danger zones from JSON file"""
        try:
            with open(data_file, 'r') as f:
                data = json.load(f)
                self.danger_zones = [DangerZone(**zone) for zone in data.get('danger_zones', [])]
                self.safe_zones = data.get('safe_zones', [])
        except FileNotFoundError:
            print(f"Warning: {data_file} not found. Using empty danger zones.")
            self.danger_zones = []
    
    def haversine_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Calculate distance between two coordinates in meters using Haversine formula
        """
        R = 6371000  # Earth's radius in meters
        
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        delta_phi = math.radians(lat2 - lat1)
        delta_lambda = math.radians(lon2 - lon1)
        
        a = math.sin(delta_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        
        return R * c
    
    def is_point_near_danger_zone(self, lat: float, lon: float, threshold: float = 150) -> Tuple[bool, DangerZone, float]:
        """
        Check if a point is near a danger zone (within threshold meters)
        Returns: (is_near, danger_zone_object, distance)
        """
        for zone in self.danger_zones:
            distance = self.haversine_distance(lat, lon, zone.latitude, zone.longitude)
            if distance <= threshold:
                return True, zone, distance
        return False, None, float('inf')
    
    def calculate_route_danger_index(self, route_points: List[Tuple[float, float]], 
                                     threshold: float = 150) -> Tuple[float, int]:
        """
        Calculate danger index for a route
        
        Args:
            route_points: List of (latitude, longitude) tuples
            threshold: Distance in meters to consider a point near danger zone
        
        Returns:
            (danger_index: float, danger_points_count: int)
        """
        total_magnitude = 0
        danger_count = 0
        processed_zones = set()  # Avoid counting same zone multiple times
        
        for lat, lon in route_points:
            is_near, zone, distance = self.is_point_near_danger_zone(lat, lon, threshold)
            
            if is_near:
                zone_key = (zone.latitude, zone.longitude)
                if zone_key not in processed_zones:
                    total_magnitude += zone.magnitude
                    danger_count += 1
                    processed_zones.add(zone_key)
        
        # Calculate average danger index (0-4 scale)
        if danger_count > 0:
            danger_index = total_magnitude / danger_count
        else:
            danger_index = 0.0
        
        return danger_index, danger_count
    
    def get_danger_level_and_color(self, danger_index: float) -> Tuple[str, str]:
        """
        Map danger index to danger level and color
        
        Returns:
            (danger_level: str, color_code: str)
        """
        if danger_index <= 0.5:
            return "green", "#00AA00"  # Green - Safe
        elif danger_index <= 1.5:
            return "yellow", "#FFFF00"  # Yellow - Moderate
        elif danger_index <= 2.5:
            return "orange", "#FFA500"  # Orange - High
        else:
            return "red", "#FF0000"  # Red - Dangerous
    
    def truncate_coordinates(self, lat: float, lon: float, decimals: int = 3) -> Tuple[float, float]:
        """Truncate coordinates to specified decimals for matching"""
        factor = 10 ** decimals
        return (
            math.floor(lat * factor) / factor,
            math.floor(lon * factor) / factor
        )


class RouteOptimizer:
    """Optimize and rank routes by safety"""
    
    @staticmethod
    def sort_routes_by_safety(routes: List[Dict]) -> List[Dict]:
        """
        Sort routes by danger index and assign safety ranking
        
        Returns routes sorted from safest to most dangerous
        """
        # Sort by danger_index ascending
        sorted_routes = sorted(routes, key=lambda x: x['danger_index'])
        
        # Assign route names and IDs
        route_names = ["Safest Route", "Moderate Route", "Dangerous Route"]
        danger_levels_map = ["green", "yellow", "red"]
        
        for idx, route in enumerate(sorted_routes):
            route['route_id'] = idx + 1
            route['route_name'] = route_names[idx] if idx < len(route_names) else f"Route {idx + 1}"
            route['danger_level'] = danger_levels_map[idx] if idx < len(danger_levels_map) else "red"
        
        return sorted_routes

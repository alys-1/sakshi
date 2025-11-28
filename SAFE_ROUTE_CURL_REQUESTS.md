# Safe Route APIs - CURL Requests

## 1. Calculate Safe Routes (POST /api/routes)

### Request 1: Shivajinagar to Koregaon Park
```bash
curl -X POST "http://localhost:8000/api/routes" \
  -H "Content-Type: application/json" \
  -d '{
    "source": {
      "latitude": 18.530582,
      "longitude": 73.847397
    },
    "destination": {
      "latitude": 18.536207,
      "longitude": 73.893974
    },
    "travel_mode": "DRIVING"
  }'
```

### Request 2: Kothrud to Hinjewadi (IT Hub)
```bash
curl -X POST "http://localhost:8000/api/routes" \
  -H "Content-Type: application/json" \
  -d '{
    "source": {
      "latitude": 18.509890,
      "longitude": 73.807182
    },
    "destination": {
      "latitude": 18.593617,
      "longitude": 73.730133
    },
    "travel_mode": "DRIVING"
  }'
```

### Request 3: Hadapsar to Viman Nagar
```bash
curl -X POST "http://localhost:8000/api/routes" \
  -H "Content-Type: application/json" \
  -d '{
    "source": {
      "latitude": 18.499535,
      "longitude": 73.925591
    },
    "destination": {
      "latitude": 18.566526,
      "longitude": 73.912239
    },
    "travel_mode": "DRIVING"
  }'
```

### Request 4: Baner to Wakad (Commercial)
```bash
curl -X POST "http://localhost:8000/api/routes" \
  -H "Content-Type: application/json" \
  -d '{
    "source": {
      "latitude": 18.559658,
      "longitude": 73.779938
    },
    "destination": {
      "latitude": 18.599300,
      "longitude": 73.762500
    },
    "travel_mode": "DRIVING"
  }'
```

### Request 5: Deccan Gymkhana to Model Colony
```bash
curl -X POST "http://localhost:8000/api/routes" \
  -H "Content-Type: application/json" \
  -d '{
    "source": {
      "latitude": 18.514948,
      "longitude": 73.834555
    },
    "destination": {
      "latitude": 18.531430,
      "longitude": 73.837450
    },
    "travel_mode": "DRIVING"
  }'
```

## 2. Alternative Safe Routes Endpoint (POST /api/routes/safe)

### Request: Magarpatta to Kharadi (IT Hub Route)
```bash
curl -X POST "http://localhost:8000/api/routes/safe" \
  -H "Content-Type: application/json" \
  -d '{
    "source": {
      "latitude": 18.515806,
      "longitude": 73.927164
    },
    "destination": {
      "latitude": 18.550985,
      "longitude": 73.934982
    },
    "travel_mode": "DRIVING"
  }'
```

## 3. Get All Danger Zones (GET /api/danger-zones)

```bash
curl -X GET "http://localhost:8000/api/danger-zones"
```

### Response will include:
- Total count: 85 danger zones
- Each zone with: latitude, longitude, magnitude, type, name

## 4. Get Statistics (GET /api/statistics)

```bash
curl -X GET "http://localhost:8000/api/statistics"
```

### Response includes:
- Total danger zones count
- Magnitude distribution (1, 2, 3, etc.)
- Type distribution (residential, commercial, market, IT hub, industrial, historic, religious)

## 5. Health Check (GET /health)

```bash
curl -X GET "http://localhost:8000/health"
```

### Response:
```json
{
  "status": "healthy",
  "message": "SafeRoute API is running"
}
```

## 6. Using Flat Coordinate Format (Alternative Request Style)

### Flat format for POST /api/routes
```bash
curl -X POST "http://localhost:8000/api/routes" \
  -H "Content-Type: application/json" \
  -d '{
    "start_latitude": 18.530582,
    "start_longitude": 73.847397,
    "end_latitude": 18.536207,
    "end_longitude": 73.893974,
    "travel_mode": "WALKING"
  }'
```

## Sample Route Response Format

```json
{
  "source": {
    "latitude": 18.530582,
    "longitude": 73.847397
  },
  "destination": {
    "latitude": 18.536207,
    "longitude": 73.893974
  },
  "routes": [
    {
      "route_id": 1,
      "route_name": "Safest Route",
      "points": [
        {"latitude": 18.530582, "longitude": 73.847397},
        ...
      ],
      "distance": 5.2,
      "duration": 12.5,
      "danger_index": 0.5,
      "danger_level": "green",
      "danger_points_count": 2,
      "color_code": "#00AA00"
    },
    ...
  ],
  "travel_mode": "DRIVING",
  "timestamp": "2025-11-28T10:30:45.123456"
}
```

## Sample Statistics Response

```json
{
  "total_danger_zones": 85,
  "magnitude_distribution": {
    "1": 35,
    "2": 50
  },
  "type_distribution": {
    "residential": 40,
    "commercial": 12,
    "market": 8,
    "it_hub": 4,
    "industrial": 8,
    "historic": 3,
    "religious": 2
  }
}
```

## Danger Zone Types in Current Data

1. **residential** - Residential areas
2. **commercial** - Commercial zones
3. **market** - Market areas (high traffic)
4. **it_hub** - IT parks and tech hubs
5. **industrial** - Industrial areas
6. **historic** - Historic landmarks
7. **religious** - Religious sites

## Testing Tips

1. **Test nearby routes** - Use coordinates from the same area (e.g., Aundh to Baner)
2. **Test far routes** - Use coordinates from opposite ends (e.g., Shivajinagar to Alandi)
3. **Check danger zones** - Routes passing near high-magnitude zones will have higher danger_index
4. **Monitor statistics** - Use /api/statistics to understand the data distribution

## Troubleshooting

- If getting `404 Not Found`, ensure app.py is running on port 8000
- If getting `500 Internal Server Error`, check safety_data.json exists in root directory
- If getting invalid coordinates error, verify latitude (-90 to 90) and longitude (-180 to 180)

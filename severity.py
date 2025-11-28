import pandas as pd

INPUT_CSV = "traffic.csv"
OUTPUT_CSV = "traffic_data_updated.csv"

def recalculate_severity(row):
    current_speed = row["current_speed"]
    free_speed = row["free_flow_speed"]
    current_tt = row["current_travel_time"]
    free_tt = row["free_flow_travel_time"]
    frc = str(row["frc"])
    road_closure = str(row["road_closure"]).lower() == "true"

    # Derived metrics
    congestion_ratio = current_speed / free_speed if free_speed > 0 else 1
    speed_reduction = (1 - congestion_ratio) * 100
    travel_delay_pct = ((current_tt - free_tt) / free_tt) * 100 if free_tt > 0 else 0

    # Robust scoring formula (TSS)
    TSS = (travel_delay_pct * 0.45) + (speed_reduction * 0.25) + (congestion_ratio * 0.15)

    # Add closure effect
    if road_closure:
        TSS += 15

    # FRC Weight
    major_road_classes = {"FRC1", "FRC2", "FRC3"}
    least_road_classes = {"FRC6", "FRC7"}
    if frc in major_road_classes:
        TSS += 10
    elif frc in least_road_classes:
        TSS -= 5

    # Final classification
    if road_closure:
        severity = "CLOSED"
    elif TSS <= 25:
        severity = "LOW"
    elif TSS <= 55:
        severity = "MODERATE"
    elif TSS <= 80:
        severity = "HEAVY"
    else:
        severity = "SEVERE"

    return pd.Series([
        severity,
        round(congestion_ratio, 2),
        round(speed_reduction, 2),
        round(travel_delay_pct, 2),
        round(TSS, 2)
    ])

# Load CSV
df = pd.read_csv(INPUT_CSV)

# Apply recalculation
df[["severity", "congestion_ratio", "speed_reduction", "travel_delay_pct", "TSS"]] = df.apply(
    recalculate_severity,
    axis=1
)

# Save file
df.to_csv(OUTPUT_CSV, index=False)

print("✓ Severity recalculated successfully using robust logic!")
print(f"Updated CSV saved to: {OUTPUT_CSV}")

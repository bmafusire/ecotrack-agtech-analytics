import logging
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ecotrack_analytics")


@dataclass
class FieldThresholds:
    min_soil_moisture_pct: float = 22.0
    max_temp_celsius: float = 34.0
    min_ndvi_index: float = 0.45


class EcoTrackClimateEngine:
    """AI-driven agricultural telemetry processor and drought/crop-stress risk scorer."""

    def __init__(self, thresholds: FieldThresholds = FieldThresholds()):
        self.thresholds = thresholds
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        data["evapotranspiration_index"] = (data["temp_celsius"] * 0.42) / (data["soil_moisture_pct"] + 1.0)
        data["moisture_deficit"] = np.maximum(0.0, self.thresholds.min_soil_moisture_pct - data["soil_moisture_pct"])
        data["heat_stress_flag"] = (data["temp_celsius"] > self.thresholds.max_temp_celsius).astype(int)
        data["vegetation_health_ratio"] = data["ndvi_index"] / self.thresholds.min_ndvi_index
        return data

    def train_risk_classifier(self, training_df: pd.DataFrame) -> None:
        features = ["soil_moisture_pct", "temp_celsius", "rainfall_mm", "ndvi_index", "evapotranspiration_index"]
        enriched = self.engineer_features(training_df)
        self.model.fit(enriched[features], enriched["stress_label"])
        logger.info("EcoTrack Random Forest stress classifier trained on %d field records.", len(enriched))

    def score_field_telemetry(self, telemetry_df: pd.DataFrame) -> pd.DataFrame:
        features = ["soil_moisture_pct", "temp_celsius", "rainfall_mm", "ndvi_index", "evapotranspiration_index"]
        enriched = self.engineer_features(telemetry_df)
        enriched["stress_probability"] = self.model.predict_proba(enriched[features])[:, 1].round(4)
        enriched["advisory_action"] = np.where(
            enriched["stress_probability"] >= 0.70,
            "CRITICAL: Trigger Automated Drip Irrigation",
            np.where(
                enriched["stress_probability"] >= 0.40,
                "WARNING: Schedule Soil Moisture Inspection",
                "NORMAL: Optimal Growth Conditions",
            ),
        )
        return enriched[["zone_id", "soil_moisture_pct", "temp_celsius", "ndvi_index", "stress_probability", "advisory_action"]]


if __name__ == "__main__":
    sample_train = pd.DataFrame({
        "soil_moisture_pct": [14.2, 28.5, 18.0, 31.0, 12.5, 25.4],
        "temp_celsius": [36.1, 24.0, 33.5, 22.8, 38.0, 26.2],
        "rainfall_mm": [0.0, 12.4, 1.2, 18.0, 0.0, 9.5],
        "ndvi_index": [0.31, 0.72, 0.44, 0.78, 0.28, 0.68],
        "stress_label": [1, 0, 1, 0, 1, 0],
    })

    live_zones = pd.DataFrame({
        "zone_id": ["ZONE-A1", "ZONE-B2", "ZONE-C3"],
        "soil_moisture_pct": [15.5, 29.0, 21.0],
        "temp_celsius": [35.4, 25.1, 31.2],
        "rainfall_mm": [0.0, 14.0, 2.5],
        "ndvi_index": [0.35, 0.74, 0.48],
    })

    engine = EcoTrackClimateEngine()
    engine.train_risk_classifier(sample_train)
    results = engine.score_field_telemetry(live_zones)
    print(results.to_string(index=False))

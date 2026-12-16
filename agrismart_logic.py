"""Pure calculation logic for AgriSmart AI.

Kept free of Streamlit/TensorFlow imports so it can be unit-tested
quickly in CI without installing the heavy ML stack.
"""

import math

MARLAS_PER_ACRE = 160
BAG_SIZE_KG = 50
UREA_N_FRACTION = 0.46
DAP_N_FRACTION = 0.18
DAP_P2O5_FRACTION = 0.46
MOP_K2O_FRACTION = 0.60


def get_severity(disease_name: str) -> str:
    """Simple heuristic to badge the severity of a detected condition."""
    name = disease_name.lower()
    if "healthy" in name:
        return "✅ Healthy"
    if "mosaic_virus" in name or "late_blight" in name or "esca" in name:
        return "🔴 High Risk"
    return "🟠 Moderate Risk"


def get_spray_weather_status(temp: float, humidity: int, rain_mm: float) -> str:
    """Classify spraying conditions from weather readings."""
    if rain_mm > 0 or humidity >= 85 or temp >= 35:
        return "high_risk"
    if rain_mm == 0 and 40 <= humidity <= 75 and 10 <= temp <= 30:
        return "favorable"
    return "marginal"


def soil_advisories(n_val: float, p_val: float, k_val: float, ph_val: float) -> list[str]:
    """Return advisory message keys for soil lab values (mg/kg and pH).

    Keys are the English UI strings, so the app can pass each through its
    translation table. An empty list means the soil looks optimal.
    """
    advisories = []
    if n_val < 100:
        advisories.append(
            "• **Nitrogen Deficiency:** Apply Urea (46% N) at the recommended dosage to boost vegetative growth."
        )
    elif n_val > 200:
        advisories.append(
            "• **Excess Nitrogen:** Reduce nitrogenous fertilizer to avoid root burn and excessive leaf growth."
        )
    if p_val < 30:
        advisories.append(
            "• **Phosphorus Deficiency:** Apply Single Super Phosphate (SSP) to support root development."
        )
    if k_val < 150:
        advisories.append(
            "• **Potassium Deficiency:** Apply Muriate of Potash (MOP) to improve disease resistance."
        )
    if ph_val < 6.0:
        advisories.append("• **Acidic Soil:** Apply agricultural limestone to raise the pH.")
    elif ph_val > 7.5:
        advisories.append("• **Alkaline Soil:** Apply elemental sulfur or gypsum to lower the pH.")
    return advisories


def fertilizer_requirements(
    n_rate: float,
    p_rate: float,
    k_rate: float,
    field_area: float,
    area_unit: str = "Acres",
) -> dict[str, float]:
    """Fertilizer quantities (kg) for nutrient targets in kg/acre.

    Assumes Urea 46-0-0, DAP 18-46-0 and MOP 0-0-60. Nitrogen supplied
    through DAP is deducted from the urea requirement.
    """
    if area_unit not in ("Acres", "Marlas"):
        raise ValueError(f"Unsupported area unit: {area_unit!r}")
    if min(n_rate, p_rate, k_rate, field_area) < 0:
        raise ValueError("Rates and field area must not be negative")

    area_acres = field_area if area_unit == "Acres" else field_area / MARLAS_PER_ACRE
    required_dap = (p_rate * area_acres) / DAP_P2O5_FRACTION
    nitrogen_from_dap = required_dap * DAP_N_FRACTION
    required_urea = max(0.0, (n_rate * area_acres - nitrogen_from_dap) / UREA_N_FRACTION)
    required_mop = (k_rate * area_acres) / MOP_K2O_FRACTION
    return {
        "urea_kg": required_urea,
        "dap_kg": required_dap,
        "mop_kg": required_mop,
        "area_acres": area_acres,
    }


def full_bags_needed(quantity_kg: float, bag_size_kg: float = BAG_SIZE_KG) -> int:
    """Whole bags needed to cover a fertilizer quantity."""
    if quantity_kg <= 0:
        return 0
    return math.ceil(quantity_kg / bag_size_kg)


# Maps this app's 19 primary-model classes to the equivalent labels used by
# the Hugging Face second-opinion model (38 PlantVillage classes).
HF_LABEL_FOR_CLASS = {
    "Apple___Apple_scab": "Apple Scab",
    "Apple___Black_rot": "Apple with Black Rot",
    "Apple___Cedar_apple_rust": "Cedar Apple Rust",
    "Apple___healthy": "Healthy Apple",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Corn (Maize) with Cercospora and Gray Leaf Spot",
    "Corn_(maize)___Common_rust_": "Corn (Maize) with Common Rust",
    "Corn_(maize)___Northern_Leaf_Blight": "Corn (Maize) with Northern Leaf Blight",
    "Corn_(maize)___healthy": "Healthy Corn (Maize) Plant",
    "Grape___Black_rot": "Grape with Black Rot",
    "Grape___Esca_(Black_Measles)": "Grape with Esca (Black Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Grape with Isariopsis Leaf Spot",
    "Grape___healthy": "Healthy Grape Plant",
    "Potato___Early_blight": "Potato with Early Blight",
    "Potato___Late_blight": "Potato with Late Blight",
    "Tomato___Bacterial_spot": "Tomato with Bacterial Spot",
    "Tomato___Late_blight": "Tomato with Late Blight",
    "Tomato___Septoria_leaf_spot": "Tomato with Septoria Leaf Spot",
    "Tomato___Target_Spot": "Tomato with Target Spot",
    "Tomato___Tomato_mosaic_virus": "Tomato Mosaic Virus",
}


def model_agreement(primary_class: str, second_opinion_label: str) -> str:
    """Compare the primary prediction with the second-opinion label.

    Returns "same", "same_crop" or "different".
    """
    expected = HF_LABEL_FOR_CLASS.get(primary_class)
    if expected and expected.lower() == second_opinion_label.strip().lower():
        return "same"
    primary_crop = primary_class.split("___")[0].lower().replace("_(maize)", "")
    label = second_opinion_label.lower()
    if primary_crop and primary_crop in label:
        return "same_crop"
    return "different"

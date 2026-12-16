import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agrismart_logic import (
    fertilizer_requirements,
    full_bags_needed,
    get_severity,
    get_spray_weather_status,
    soil_advisories,
)


class TestSeverity:
    def test_healthy(self):
        assert get_severity("Apple___healthy") == "✅ Healthy"

    @pytest.mark.parametrize(
        "name",
        ["Tomato___Tomato_mosaic_virus", "Potato___Late_blight", "Grape___Esca_(Black_Measles)"],
    )
    def test_high_risk(self, name):
        assert get_severity(name) == "🔴 High Risk"

    def test_moderate_default(self):
        assert get_severity("Corn_(maize)___Common_rust_") == "🟠 Moderate Risk"


class TestSprayWeather:
    def test_favorable(self):
        assert get_spray_weather_status(25, 60, 0) == "favorable"

    @pytest.mark.parametrize("temp,humidity,rain", [(25, 60, 2), (25, 90, 0), (38, 60, 0)])
    def test_high_risk(self, temp, humidity, rain):
        assert get_spray_weather_status(temp, humidity, rain) == "high_risk"

    def test_marginal_when_too_dry(self):
        assert get_spray_weather_status(25, 30, 0) == "marginal"


class TestSoilAdvisories:
    def test_optimal_soil_has_no_advisories(self):
        assert soil_advisories(140, 45, 180, 6.5) == []

    def test_deficiencies_and_acidic(self):
        result = soil_advisories(50, 10, 100, 5.5)
        assert len(result) == 4
        assert any("Nitrogen Deficiency" in item for item in result)
        assert any("Acidic Soil" in item for item in result)

    def test_excess_nitrogen_and_alkaline(self):
        result = soil_advisories(250, 45, 180, 8.2)
        assert any("Excess Nitrogen" in item for item in result)
        assert any("Alkaline Soil" in item for item in result)


class TestFertilizer:
    def test_default_one_acre(self):
        result = fertilizer_requirements(60, 30, 30, 1.0, "Acres")
        assert result["dap_kg"] == pytest.approx(30 / 0.46)
        nitrogen_from_dap = result["dap_kg"] * 0.18
        assert result["urea_kg"] == pytest.approx((60 - nitrogen_from_dap) / 0.46)
        assert result["mop_kg"] == pytest.approx(50.0)

    def test_marlas_convert_to_acres(self):
        acres = fertilizer_requirements(60, 30, 30, 1.0, "Acres")
        marlas = fertilizer_requirements(60, 30, 30, 160, "Marlas")
        assert marlas == pytest.approx(acres)

    def test_urea_never_negative(self):
        # DAP alone supplies more nitrogen than the small N target.
        result = fertilizer_requirements(5, 100, 0, 1.0)
        assert result["urea_kg"] == 0.0

    def test_zero_targets(self):
        result = fertilizer_requirements(0, 0, 0, 2.0)
        assert result["urea_kg"] == result["dap_kg"] == result["mop_kg"] == 0.0

    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError):
            fertilizer_requirements(60, 30, 30, 1.0, "Hectares")
        with pytest.raises(ValueError):
            fertilizer_requirements(-1, 30, 30, 1.0)


class TestBags:
    @pytest.mark.parametrize("kg,bags", [(0, 0), (1, 1), (50, 1), (51, 2), (130.4, 3)])
    def test_full_bags(self, kg, bags):
        assert full_bags_needed(kg) == bags
        assert bags == (math.ceil(kg / 50) if kg > 0 else 0)


class TestModelAgreement:
    def test_same_condition(self):
        from agrismart_logic import model_agreement

        assert model_agreement("Corn_(maize)___Common_rust_", "Corn (Maize) with Common Rust") == "same"
        assert model_agreement("Apple___healthy", "Healthy Apple") == "same"

    def test_same_crop_different_disease(self):
        from agrismart_logic import model_agreement

        assert model_agreement("Tomato___Late_blight", "Tomato with Early Blight") == "same_crop"

    def test_different_crop(self):
        from agrismart_logic import model_agreement

        assert model_agreement("Corn_(maize)___Common_rust_", "Healthy Blueberry Plant") == "different"


class TestImageQuality:
    def test_sharp_bright_image(self):
        from agrismart_logic import image_quality

        pixels = [[(x * 37 + y * 91) % 256 for x in range(20)] for y in range(20)]
        result = image_quality(pixels)
        assert not result["blurry"]

    def test_flat_image_is_blurry_and_dark(self):
        from agrismart_logic import image_quality

        result = image_quality([[30] * 10 for _ in range(10)])
        assert result["blurry"] and result["too_dark"]


class TestSprayMix:
    def test_totals(self):
        from agrismart_logic import spray_mix

        result = spray_mix(2.0, 100, 2.5, tank_litres=16)
        assert result["total_water_litres"] == 250
        assert result["total_product"] == 500
        assert result["product_per_tank"] == 32
        assert result["tanks"] == 16

    def test_invalid(self):
        from agrismart_logic import spray_mix

        with pytest.raises(ValueError):
            spray_mix(2.0, 100, 1, tank_litres=0)


class TestWeatherAlerts:
    def test_fungal_and_rain(self):
        from agrismart_logic import weather_alerts

        alerts = weather_alerts(22, 90, 8, wind_kmh=30)
        assert "fungal_risk" in alerts and "rain_expected" in alerts and "wind_no_spray" in alerts

    def test_good_window(self):
        from agrismart_logic import weather_alerts

        assert weather_alerts(25, 60, 0, wind_kmh=5) == ["good_spray_window"]


def test_whatsapp_url():
    from agrismart_logic import whatsapp_share_url

    url = whatsapp_share_url("Diagnosis: Grape Black Rot (81.7%)")
    assert url.startswith("https://wa.me/?text=Diagnosis%3A")

"""Seasonal sowing advice from weather readings."""

from datetime import datetime

from translations import URDU_UI


def get_weather_sowing_advice(
    temp: float,
    humidity: int,
    month: int | None = None,
    ui_language: str = "English",
) -> tuple[str, str, list[tuple[str, str]], list[tuple[str, str]], str]:
    current_month = month if month is not None else datetime.now().month
    is_rabi = current_month in (10, 11, 12, 1, 2, 3)
    is_urdu = ui_language == "اردو"
    tr = (lambda text: URDU_UI.get(text, text)) if is_urdu else (lambda text: text)

    if is_rabi:
        season = tr("Rabi Season")
        season_period = "اکتوبر تا مارچ" if is_urdu else "Oct–Mar"
        if 12 <= temp <= 25:
            major_crops = [
                ("🌾 گندم" if is_urdu else "🌾 Wheat", "موزوں مقامی قسم منتخب کرکے مناسب نمی والی تیار زمین میں بروقت بوائی کریں۔" if is_urdu else "Sow a locally recommended variety in a prepared, adequately moist seedbed."),
                ("🌻 سرسوں" if is_urdu else "🌻 Mustard", "مقامی سفارش کے مطابق قسم اور بوائی کا وقت منتخب کریں۔" if is_urdu else "Choose a locally recommended variety and sowing date."),
            ]
        elif temp > 25:
            major_crops = [
                ("🌾 گندم" if is_urdu else "🌾 Wheat", "ربیع کی اہم فصل ہے؛ موجودہ درجہ حرارت قدرے گرم ہے، اس لیے مقامی بوائی کے وقت کی تصدیق کریں۔" if is_urdu else "A key Rabi crop; current temperatures are warm, so confirm the local sowing window."),
                ("🌻 سرسوں" if is_urdu else "🌻 Mustard", "ربیع کی اہم فصل ہے؛ کھیت تیار کریں اور مقامی زرعی مشورے کے مطابق بوائی کریں۔" if is_urdu else "A key Rabi crop; prepare the field and follow local sowing advice."),
            ]
        else:
            major_crops = [
                ("🌾 گندم" if is_urdu else "🌾 Wheat", "ربیع میں کاشت ہو سکتی ہے؛ دیر سے بوائی کے لیے موزوں قسم مقامی مشورے سے منتخب کریں۔" if is_urdu else "Still fits the Rabi calendar; confirm a suitable late-sowing variety locally."),
                ("🌻 سرسوں" if is_urdu else "🌻 Mustard", "بوائی کی موزوں قسم اور وقت کے لیے مقامی زرعی ماہر سے مشورہ کریں۔" if is_urdu else "Check local guidance for a suitable variety and sowing date."),
            ]

        if temp <= 26:
            winter_vegetables = [
                ("🥔 آلو" if is_urdu else "🥔 Potato", "صحت مند بیج اور نکاسی والی زمین استعمال کریں۔" if is_urdu else "Use healthy seed and well-drained soil."),
                ("🫛 مٹر" if is_urdu else "🫛 Peas", "ٹھنڈے موسم میں بوائی کریں اور مٹی میں مناسب نمی رکھیں۔" if is_urdu else "Sow in cool weather and maintain even soil moisture."),
                ("🧄 لہسن" if is_urdu else "🧄 Garlic", "صحت مند جوئے نکاسی والی زمین میں لگائیں۔" if is_urdu else "Plant healthy cloves in well-drained soil."),
            ]
        else:
            winter_vegetables = [
                ("🥔 آلو" if is_urdu else "🥔 Potato", "موزوں ٹھنڈے وقت تک کیاریاں تیار کریں اور مقامی بوائی کی تاریخ دیکھیں۔" if is_urdu else "Prepare beds and confirm local timing before planting in cooler weather."),
                ("🫛 مٹر" if is_urdu else "🫛 Peas", "موجودہ گرمی میں انتظار کریں؛ ٹھنڈے موسم میں بوائی زیادہ موزوں ہے۔" if is_urdu else "Wait for cooler weather; current temperatures are warm for sowing."),
                ("🧄 لہسن" if is_urdu else "🧄 Garlic", "مقامی سفارش کے مطابق ٹھنڈے موسم میں جوئے لگائیں۔" if is_urdu else "Plant cloves in cooler weather following local guidance."),
            ]
    else:
        season = tr("Kharif Season")
        season_period = "اپریل تا ستمبر" if is_urdu else "Apr–Sep"
        if 20 <= temp <= 35:
            major_crops = [
                ("🌽 مکئی" if is_urdu else "🌽 Maize", "مقامی خریف کیلنڈر کے مطابق کاشت کریں۔" if is_urdu else "Sow according to the local Kharif calendar."),
                ("☁️ کپاس" if is_urdu else "☁️ Cotton", "مقامی سفارش کردہ قسم اور دستیاب آبپاشی کو مدنظر رکھیں۔" if is_urdu else "Use a locally recommended variety and ensure irrigation is available."),
                ("🌾 دھان" if is_urdu else "🌾 Rice", "صرف وہاں کاشت کریں جہاں پانی، زمین اور مقامی وقت موزوں ہو۔" if is_urdu else "Plant only where water supply, soil, and local timing are suitable."),
            ]
        elif temp > 35:
            major_crops = [
                ("🌽 مکئی" if is_urdu else "🌽 Maize", "شدید گرمی میں پودوں کو دباؤ ہو سکتا ہے؛ آبپاشی یقینی بنائیں۔" if is_urdu else "Heat stress is possible; ensure reliable irrigation."),
                ("☁️ کپاس" if is_urdu else "☁️ Cotton", "بوائی سے پہلے مقامی موسم اور پانی کی دستیابی دیکھیں۔" if is_urdu else "Check local weather and water availability before sowing."),
            ]
        else:
            major_crops = [
                ("🌽 مکئی" if is_urdu else "🌽 Maize", "موجودہ درجہ حرارت میں پودوں کی ابتدائی بڑھوتری سست ہو سکتی ہے؛ مقامی وقت کی تصدیق کریں۔" if is_urdu else "Cool conditions may slow establishment; confirm the local sowing window."),
                ("☁️ کپاس" if is_urdu else "☁️ Cotton", "موزوں درجہ حرارت آنے تک بوائی مؤخر کرنے پر غور کریں۔" if is_urdu else "Consider waiting for a more suitable temperature before sowing."),
            ]
        winter_vegetables = [
            ("🗓️ سرمائی سبزیاں" if is_urdu else "🗓️ Winter vegetables", "ابھی ان کی بنیادی بوائی کا وقت نہیں؛ ربیع کے موسم کے لیے بیج اور کیاریاں تیار کریں۔" if is_urdu else "Outside their main sowing window; prepare seed and beds for Rabi."),
        ]

    if humidity >= 80:
        moisture_note = "زیادہ نمی میں پھپھوندی کا خطرہ بڑھ سکتا ہے؛ پانی کھڑا نہ ہونے دیں، ہوا کی آمدورفت رکھیں اور پتوں کے دھبوں پر نظر رکھیں۔" if is_urdu else "High humidity can increase fungal risk; avoid waterlogged beds, allow airflow, and monitor for leaf spots."
    elif humidity < 40:
        moisture_note = "نمی کم ہے؛ اگاؤ کے دوران زمین میں یکساں نمی رکھیں اور ننھے پودوں کو خشک نہ ہونے دیں۔" if is_urdu else "Humidity is low; keep the seedbed evenly moist during germination and protect seedlings from drying out."
    else:
        moisture_note = "نمی معتدل ہے؛ مٹی میں یکساں نمی رکھیں اور ضرورت سے زیادہ پانی نہ دیں۔" if is_urdu else "Humidity is moderate; maintain even soil moisture and avoid overwatering."

    return season, season_period, major_crops, winter_vegetables, moisture_note


def fetch_open_meteo(city: str) -> dict | None:
    """Free weather (no API key) from Open-Meteo for a city name."""
    import requests

    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1},
        timeout=8,
    ).json()
    results = geo.get("results") or []
    if not results:
        return None
    place = results[0]
    forecast = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
            "daily": "precipitation_sum",
            "timezone": "auto",
        },
        timeout=8,
    ).json()
    current = forecast.get("current", {})
    daily = forecast.get("daily", {})
    rain_today = (daily.get("precipitation_sum") or [0])[0] or 0
    return {
        "place": f"{place['name']}, {place.get('country', '')}".strip(", "),
        "temp": current.get("temperature_2m", 0),
        "humidity": current.get("relative_humidity_2m", 0),
        "rain_mm": max(current.get("precipitation", 0) or 0, rain_today),
        "wind_kmh": current.get("wind_speed_10m", 0),
    }

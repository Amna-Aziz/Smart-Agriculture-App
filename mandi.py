"""Daily Punjab mandi prices (AMIS data via MandiOye public pages)."""

import re

import requests

_ITEM = re.compile(
    r'commodityName:"(?P<commodity>[^"]+)",citySlug:"[^"]*",cityName:"(?P<city>[^"]+)",'
    r'priceDate:"(?P<date>[^"]+)",min:(?P<min>[0-9.]+),max:(?P<max>[0-9.]+),fqp:(?P<fqp>[0-9.]+)'
)


def fetch_mandi_prices(crop: str, city: str = "") -> list[dict]:
    """Latest reported prices for a crop, optionally filtered by city slug."""
    params = {"q": crop}
    if city:
        params["city"] = city.lower().replace(" ", "")
    response = requests.get("https://mandioye.com/amis", params=params, timeout=20)
    response.raise_for_status()
    prices = []
    for match in _ITEM.finditer(response.text):
        row = match.groupdict()
        if crop.lower() not in row["commodity"].lower():
            continue
        prices.append({
            "commodity": row["commodity"],
            "city": row["city"],
            "date": row["date"],
            "min": float(row["min"]),
            "max": float(row["max"]),
            "fqp": float(row["fqp"]),
        })
    return prices

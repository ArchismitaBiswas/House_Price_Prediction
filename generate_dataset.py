import pandas as pd
import random

locations = [
    "Urban",
    "Suburban",
    "Rural",
    "City Center",
    "Industrial"
]

rows = []

for _ in range(5000):

    area = random.randint(600, 4500)

    bedrooms = random.randint(1, 6)

    bathrooms = random.randint(1, 5)

    location = random.choice(locations)

    property_age = random.randint(0, 30)

    # Location effect
    location_bonus = {
        "Urban": 700000,
        "Suburban": 450000,
        "Rural": 150000,
        "City Center": 1000000,
        "Industrial": 250000
    }

    price = (
        area * 1800
        + bedrooms * 250000
        + bathrooms * 180000
        - property_age * 35000
        + location_bonus[location]
        + random.randint(-120000, 120000)
    )

    rows.append([
        area,
        bedrooms,
        bathrooms,
        location,
        property_age,
        price
    ])

df = pd.DataFrame(
    rows,
    columns=[
        "Area",
        "Bedrooms",
        "Bathrooms",
        "Location",
        "Property Age",
        "Price"
    ]
)

df.to_csv("data/house_prices.csv", index=False)

print("Dataset Generated Successfully!")
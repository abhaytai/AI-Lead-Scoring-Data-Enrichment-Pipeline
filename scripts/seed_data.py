"""Generate 1000 realistic synthetic contacts for training and testing."""

from __future__ import annotations

import csv
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "raw"

# Indian first names (common in Bunts/Mumbai community)
FIRST_NAMES_MALE = [
    "Aarav", "Aditya", "Akash", "Amit", "Anand", "Arjun", "Ashwin", "Bharat",
    "Chirag", "Deepak", "Ganesh", "Girish", "Harish", "Jayesh", "Karthik",
    "Mahesh", "Mohan", "Naresh", "Nikhil", "Pranav", "Rahul", "Rajesh",
    "Ramesh", "Rohit", "Sachin", "Sanjay", "Sunil", "Suresh", "Varun", "Vikram",
    "Vishal", "Vivek", "Yogesh", "Ajay", "Abhishek", "Dinesh", "Gaurav",
    "Hemant", "Ishaan", "Kunal", "Manish", "Neeraj", "Omkar", "Prasad",
    "Ritesh", "Sagar", "Tushar", "Umesh", "Vinod", "Yash",
]

FIRST_NAMES_FEMALE = [
    "Aarti", "Anita", "Anjali", "Bhavna", "Deepa", "Divya", "Gayatri",
    "Harini", "Isha", "Jayashree", "Kavya", "Lakshmi", "Meera", "Neha",
    "Pallavi", "Pooja", "Priya", "Rashmi", "Riya", "Sakshi", "Sangeeta",
    "Shreya", "Sneha", "Sonali", "Sunita", "Swati", "Tanvi", "Uma",
    "Vandana", "Vidya", "Aditi", "Bhakti", "Chitra", "Durga", "Esha",
    "Gargi", "Hema", "Indira", "Jyoti", "Kriti", "Lata", "Mona",
    "Nandini", "Padma", "Radha", "Sarita", "Tara", "Usha", "Veena", "Yamini",
]

LAST_NAMES = [
    "Shetty", "Rao", "Hegde", "Kamath", "Pai", "Nayak", "Shenoy", "Bhat",
    "Kudva", "Prabhu", "Suvarna", "Salian", "Kini", "Kotian", "Bangera",
    "Poojary", "Devadiga", "Ballal", "Alva", "Kulal", "Shet", "Naik",
    "Patel", "Shah", "Desai", "Joshi", "Kulkarni", "Patil", "More",
    "Pawar", "Jadhav", "Shinde", "Chavan", "Gaikwad", "Sharma", "Gupta",
    "Singh", "Kumar", "Verma", "Mishra",
]

CITIES_WEIGHTS = {
    # Local (Mumbai area) - higher weight
    "Mumbai": 0.25, "Navi Mumbai": 0.08, "Thane": 0.08, "Kalyan": 0.04,
    "Dombivli": 0.03, "Panvel": 0.03, "Borivali": 0.03, "Andheri": 0.03,
    "Dadar": 0.02, "Bandra": 0.02, "Kurla": 0.02, "Ghatkopar": 0.02,
    "Mulund": 0.02, "Vasai": 0.02, "Virar": 0.02, "Mira Road": 0.02,
    # Regional
    "Pune": 0.05, "Nashik": 0.02, "Ratnagiri": 0.02,
    # Karnataka (Bunts community)
    "Mangalore": 0.04, "Udupi": 0.03, "Hubli": 0.01,
    # Other
    "Bangalore": 0.03, "Goa": 0.02, "Delhi": 0.01,
    "Kolhapur": 0.01, "Nagpur": 0.01, "Hyderabad": 0.01,
    "Ahmedabad": 0.01, "Surat": 0.01,
}

CHANNELS = ["meta_ads", "google_ads", "organic", "referral", "walk_in", "whatsapp", "website_form"]
CHANNEL_WEIGHTS = [0.20, 0.15, 0.10, 0.15, 0.10, 0.15, 0.15]

COURSES = ["BMS", "BAF", "BBI", "BSc IT", "BCA", "BCom", "BA", "BMM", "BSc", "MA", "MCom"]
COURSE_WEIGHTS = [0.15, 0.12, 0.10, 0.12, 0.10, 0.12, 0.08, 0.06, 0.05, 0.05, 0.05]

EMAIL_DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "rediffmail.com"]


def generate_phone() -> str:
    """Generate a realistic Indian mobile number."""
    prefixes = ["98", "97", "96", "95", "91", "90", "89", "88", "87", "86", "85", "84", "83", "82", "81", "80", "79", "78", "77", "76", "75", "74", "73", "72", "71", "70"]
    prefix = random.choice(prefixes)
    remaining = "".join([str(random.randint(0, 9)) for _ in range(8)])
    return f"+91{prefix}{remaining}"


def generate_email(first_name: str, last_name: str) -> str | None:
    """Generate an email address (30% chance of None)."""
    if random.random() < 0.30:
        return None
    domain = random.choice(EMAIL_DOMAINS)
    separator = random.choice([".", "_", ""])
    num = random.choice(["", str(random.randint(1, 99))])
    return f"{first_name.lower()}{separator}{last_name.lower()}{num}@{domain}"


def generate_contact(index: int) -> dict:
    """Generate a single realistic contact."""
    is_female = random.random() < 0.45
    first_name = random.choice(FIRST_NAMES_FEMALE if is_female else FIRST_NAMES_MALE)
    last_name = random.choice(LAST_NAMES)

    cities = list(CITIES_WEIGHTS.keys())
    city_weights = list(CITIES_WEIGHTS.values())
    city = random.choices(cities, weights=city_weights, k=1)[0]

    channel = random.choices(CHANNELS, weights=CHANNEL_WEIGHTS, k=1)[0]
    course = random.choices(COURSES, weights=COURSE_WEIGHTS, k=1)[0]

    # Inquiry date: last 180 days
    days_ago = random.randint(1, 180)
    inquiry_date = datetime.utcnow() - timedelta(days=days_ago)
    inquiry_date = inquiry_date.replace(
        hour=random.randint(8, 21),
        minute=random.randint(0, 59),
    )

    # Last interaction: between inquiry and now (70% chance)
    last_interaction = None
    if random.random() < 0.70:
        touch_days = random.randint(0, days_ago)
        last_interaction = datetime.utcnow() - timedelta(days=touch_days)

    interaction_count = random.choices(
        range(0, 12), weights=[15, 20, 18, 14, 10, 8, 5, 4, 2, 2, 1, 1], k=1
    )[0]

    brochure = random.random() < 0.35
    whatsapp_opted = random.random() < 0.40
    parent_contacted = random.random() < 0.20

    # Conversion label (~12% positive)
    # Higher conversion for: referral/walk_in, high interaction, parent contacted, local
    conversion_prob = 0.06  # base
    if channel in ("referral", "walk_in"):
        conversion_prob += 0.08
    if interaction_count >= 3:
        conversion_prob += 0.04
    if parent_contacted:
        conversion_prob += 0.06
    if city in ("Mumbai", "Navi Mumbai", "Thane", "Dadar", "Bandra", "Andheri", "Borivali"):
        conversion_prob += 0.03
    if brochure:
        conversion_prob += 0.02
    if whatsapp_opted:
        conversion_prob += 0.02
    if days_ago < 30:
        conversion_prob += 0.03

    converted = 1 if random.random() < min(conversion_prob, 0.60) else 0

    state_map = {
        "Mumbai": "Maharashtra", "Navi Mumbai": "Maharashtra", "Thane": "Maharashtra",
        "Kalyan": "Maharashtra", "Dombivli": "Maharashtra", "Panvel": "Maharashtra",
        "Borivali": "Maharashtra", "Andheri": "Maharashtra", "Dadar": "Maharashtra",
        "Bandra": "Maharashtra", "Kurla": "Maharashtra", "Ghatkopar": "Maharashtra",
        "Mulund": "Maharashtra", "Vasai": "Maharashtra", "Virar": "Maharashtra",
        "Mira Road": "Maharashtra", "Pune": "Maharashtra", "Nashik": "Maharashtra",
        "Ratnagiri": "Maharashtra", "Kolhapur": "Maharashtra", "Nagpur": "Maharashtra",
        "Mangalore": "Karnataka", "Udupi": "Karnataka", "Hubli": "Karnataka",
        "Bangalore": "Karnataka", "Goa": "Goa", "Delhi": "Delhi",
        "Hyderabad": "Telangana", "Ahmedabad": "Gujarat", "Surat": "Gujarat",
    }

    return {
        "contact_id": str(uuid.uuid4()),
        "full_name": f"{first_name} {last_name}",
        "email": generate_email(first_name, last_name),
        "phone": generate_phone(),
        "city": city,
        "state": state_map.get(city, "Maharashtra"),
        "source_channel": channel,
        "course_interest": course,
        "inquiry_date": inquiry_date.isoformat(),
        "last_interaction": last_interaction.isoformat() if last_interaction else "",
        "interaction_count": interaction_count,
        "brochure_downloaded": brochure,
        "whatsapp_opted_in": whatsapp_opted,
        "parent_contacted": parent_contacted,
        "previous_score": round(random.uniform(0.1, 0.9), 2) if random.random() < 0.3 else "",
        "converted": converted,
    }


def main() -> None:
    """Generate seed data and write to CSV."""
    random.seed(42)
    np.random.seed(42)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "seed_contacts.csv"

    contacts = [generate_contact(i) for i in range(1000)]

    # Write CSV
    fieldnames = list(contacts[0].keys())
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(contacts)

    # Stats
    converted = sum(1 for c in contacts if c["converted"] == 1)
    print(f"Generated {len(contacts)} contacts")
    print(f"Conversion rate: {converted / len(contacts) * 100:.1f}%")
    print(f"Saved to: {output_path}")

    # Channel distribution
    from collections import Counter
    channel_dist = Counter(c["source_channel"] for c in contacts)
    print(f"\nChannel distribution:")
    for ch, cnt in channel_dist.most_common():
        print(f"  {ch}: {cnt}")

    city_dist = Counter(c["city"] for c in contacts)
    print(f"\nTop 10 cities:")
    for city, cnt in city_dist.most_common(10):
        print(f"  {city}: {cnt}")


if __name__ == "__main__":
    main()

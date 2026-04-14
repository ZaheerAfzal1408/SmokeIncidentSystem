import os
import sys
import pandas as pd
import logging

# --- Asset Mappings ---
# Consolidating all zones into a master dictionary for easier lookup
ALL_MAPPINGS = {
    "Zone 1": {
        "3RKXvuYHwqP06wXeRWxjWz": "Auditors Room",
        "7826DZrApgxTcamNfN9kHg": "Canteen",
        "3rAIKzsEbZG5gzFZelxabF": "CCTV Room",
        "5mPVIJF5Nh4CqR3QUYpAjR": "Decanting Area New",
        "2qO9MTDE5VPFmjCoX0fNE6": "Gate 2 Offices",
        "7h8pO3UHm6nTyv42vuQzXi": "Kitchen",
        "6Mdop5HdEcc7vDO8eRVdLM": "Main Offices Directors",
        "6ZSxNeX8SYe6flIsocchM3": "Main Offices Management 1F",
        "63AirSNaI5wztdEUFFUs23": "Main Offices Management gf",
        "4iwqa2ceLXFdLGt7mHathd": "Small Carton Store"
    },
    "Zone 2/QAD": {
        "7N9LOGb2KLw7czE3TrdiOB": "Qad Lab 1f",
        "7cLqitJnGFzPy1DO36Fcm5": "Qad Lab gf",
    },
    "Zone 2/Retention Lab": {
        "2DQumzp7GYynNRWmqjgssU": "Retention Lab",
    },
    "Zone 2/Refinery": {
        "70LHHeMiANoMM7EB1AmtLr": "1st F",
        "3YPZxzT2uVE4OAIxhuLHUp": "2nd F",
    },
    "Zone 2/GF": {
        "2xiR0IkPjlnm31IQmB7DdC": "GF",
    },
    "Zone 3": {
        "5Nef89z6z9YaKrZPoazQRZ": "Physical Refinery"
    },
    "Zone 4": {
        "5TPAQczKDsOvUlNKwh2pSU": "Tin Store",
        "6USUZXtavHDFYEIWBW80cx": "U&M Workshop Office",
        "7ia0tKsN1oYAmMjCgarxMZ": "Main Store Record Room",
        "2wuqtq8RvUObWbVi1u9B2o": "UIL Boiler Office",
        "3g7fCBJptu14QJZhWeCHuz": "Main Store",
        "7gcv0C95T5HLTkJviCwL9p": "E&I Change Room",
        "6Nxf6VhU4LCi7DV8pgV8iz": "Main Store Back Side",
        "4ucS8LJaADJ0CzZqtRmto5": "RO Plant Control Room",
        "6QCFyciztEoKeK4kGx2YmD": "Chemical Store",
        "3KbEN9RpjWIxIyxWCxQa5E": "UIL Boiler",
        "4yTThESvBoBi1qBa2bEr0e": "Carton Store",
        "2JmJWr5dDSfIYMYluAZMej": "Bucket Wrapping",
        "6bXBQgsCVgunQ5SE7wXtsU": "Scrap Yard",
        "6zN8mxp4M1ulxzrojMQ7tB": "Power House",
        "65lPqyU6ASwTV6icd51kur": "LT Room",
        "5NAujjYIOPW4LeM6EjBt4p": "Generator Control Room",
        "6psOOURHXm9wN1HWGxVSch": "RO Plant",
        "3GH0tB0HlaFe64ISu2wRGB": "Hydrogenation",
        "3EFpNtIXf36rTFO4J4D7jU": "Generator Room",
        "4LF2fCGIaBXgWnKS5yBjRX": "E&I Workshop",
        "2NCBPptuGnYZRRvz0ppEDW": "U&M Workshop",
        "2Qf1bWPY3EquFKq7bBdw2d": "U&M Changing Room",
        "21ajjPOsoluMMI0vSSTEqs": "Bucket Storage Area"
    },
    "Zone 5/Mezanine Floor": {
        "5Y5EshMjQn2Q9KYIEIg8VR": "Solar Control Room",
        "6NnZAks2aXwrzhKD06xsum": "Office"
    }
}

# Flat dictionary for quick ID-to-Name lookups
FLAT_MAPPINGS = {id: name for zone in ALL_MAPPINGS.values() for id, name in zone.items()}

def get_asset_name(asset_id):
    """Returns the user-friendly name for a given hash ID."""
    return FLAT_MAPPINGS.get(asset_id, asset_id)

def get_asset_id(name):
    """Returns the hash ID for a given name (case-insensitive)."""
    search_name = name.lower().strip()
    for aid, n in FLAT_MAPPINGS.items():
        if n.lower() == search_name:
            return aid
    return None

# --- Database Layer Setup ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
backend_path = os.path.join(project_root, 'backend')
if backend_path not in sys.path:
    sys.path.append(backend_path)

try:
    from database import db_utils 
    execute_query = db_utils.execute_query
except ImportError as e:
    logging.error(f"Failed to import db_utils: {e}. Ensure backend path is correct.")
    def execute_query(*args, **kwargs): return []

logger = logging.getLogger(__name__)

# --- New Optimized Fetcher ---



def fetch_smoke_data(asset_id: str, days: int = 30):
    """
    Retrieves temperature, humidity, battery metrics, and warnings 
    from the asset_datapoint table for Smoke Alarms.
    """
    asset_name = get_asset_name(asset_id)
    
    query = f"""
        SELECT 
            d.attribute_name AS sensor_node,
            (d.value->>'temp')::float AS temp, 
            (d.value->>'humi')::float AS humi,
            (d.value->>'bat_voltage')::float AS bat_voltage,
            (d.value->>'bat_percent')::float AS bat_percent,
            (d.value->>'warn')::text AS warn,
            d.timestamp AS sensor_timestamp
        FROM openremote.asset_datapoint d
        WHERE d.entity_id = %s
        AND d.timestamp >= NOW() - INTERVAL '{days} days'
        AND d.attribute_name ILIKE 'sensor%%'
        ORDER BY d.timestamp DESC
    """
    
    try:
        results = execute_query(query, (asset_id,))
        if not results:
            logger.info(f"No data found for {asset_name} ({asset_id})")
            return pd.DataFrame()
        
        df = pd.DataFrame(results)
        df['sensor_timestamp'] = pd.to_datetime(df['sensor_timestamp'])
        logger.info(f"Retrieved {len(df)} rows for {asset_name}")
        return df
    except Exception as e:
        logger.error(f"Error fetching data for {asset_id}: {e}")
        return None
import os
import sys
import threading
import time
import pandas as pd
import logging

# --- Database Layer Setup ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
backend_path = os.path.join(project_root, 'backend')
if backend_path not in sys.path:
    sys.path.append(backend_path)

try:
    from backend.database import db_utils 
    execute_query = db_utils.execute_query
except ImportError as e:
    # Try alternate import path based on previous errors
    try:
        from database import db_utils
        execute_query = db_utils.execute_query
    except ImportError as e2:
        logging.error(f"Failed to import db_utils: {e2}. Ensure backend path is correct.")
        def execute_query(*args, **kwargs): return []

logger = logging.getLogger(__name__)

# --- Dynamic Caches ---
ASSET_CACHE = {}   # {asset_id: asset_name}
ZONE_CACHE = {}    # {asset_id: zone_name}

# --- Fetch Smoke Assets from DB (Hierarchical) ---
def fetch_smoke_assets():
    print("\n[ASSET_MAPPING] Fetching hierarchical smoke assets from DB...")

    query = """
        WITH RECURSIVE hierarchy AS (
            -- Start with "Smoke Alarm System" roots
            SELECT 
                id, 
                name, 
                parent_id, 
                NULL::text as zone_path,
                0 as depth
            FROM openremote.asset 
            WHERE name = 'Smoke Alarm System'
            
            UNION ALL
            
            -- Recursively join children
            SELECT 
                a.id, 
                a.name, 
                a.parent_id,
                CASE 
                    WHEN h.depth = 0 THEN a.name -- This is 'Zone 1', 'Zone 2', etc.
                    ELSE h.zone_path || '/' || a.name -- Append sub-zones
                END as zone_path,
                h.depth + 1 as depth
            FROM openremote.asset a
            JOIN hierarchy h ON a.parent_id = h.id
        )
        SELECT 
            id, 
            name, 
            zone_path
        FROM hierarchy 
        WHERE depth > 0 
        -- Identify assets (usually leaf nodes in the 'Smoke Alarm System' group)
        AND id NOT IN (SELECT DISTINCT parent_id FROM openremote.asset WHERE parent_id IS NOT NULL)
        -- Filter out known system nodes that aren't rooms
        AND name NOT IN ('ControlNode', 'GSM', 'MCB001', 'zone1Main')
    """

    try:
        results = execute_query(query)

        print(f"[ASSET_MAPPING] Raw DB Results Count: {len(results)}")

        asset_map = {}
        zone_map = {}

        # The 'zone_path' for a leaf node will be e.g. 'Zone 2/QAD/Qad Lab 1f'
        # We want the zone to be everything BEFORE the last name. 
        # But wait, the query already constructs 'zone_path' including the current name at the leaf.
        # Let's adjust the query or Python logic to get the parent path as 'Zone'.

        for row in results:
            full_path = row["zone_path"] if row["zone_path"] else "Unknown"
            
            # Split path to separate the room name from its zone hierarchy
            if '/' in full_path:
                parts = full_path.split('/')
                zone_name = "/".join(parts[:-1]) # Everything except the last part
                asset_name = parts[-1] 
            else:
                zone_name = full_path # If it's just 'Zone 1', it's the zone itself? No, that shouldn't happen for leaf nodes.
                asset_name = row["name"]

            # Special case: if the leaf node is directly under "Smoke Alarm System" (shouldn't happen given screenshots)
            if not zone_name or zone_name == asset_name:
                zone_name = "General"

            # print(f"[ASSET_MAPPING] Loaded → {asset_name} ({row['id']}) | Zone: {zone_name}")
            asset_map[row["id"]] = asset_name
            zone_map[row["id"]] = zone_name

        print(f"[ASSET_MAPPING] Total Assets Loaded: {len(asset_map)}\n")

        return asset_map, zone_map

    except Exception as e:
        print(f"[ASSET_MAPPING ERROR] {e}")
        return {}, {}

# --- Load Cache ---
def load_assets():
    global ASSET_CACHE, ZONE_CACHE
    ASSET_CACHE, ZONE_CACHE = fetch_smoke_assets()
    print("[ASSET_MAPPING] Cache Ready\n")

# --- Auto Refresh Cache ---
def auto_refresh_assets(interval=1800):
    def loop():
        while True:
            time.sleep(interval)
            load_assets()

    threading.Thread(target=loop, daemon=True).start()

# Initialize cache immediately upon import
load_assets()
auto_refresh_assets()

# --- Lookup Functions ---
def get_asset_name(asset_id):
    """Returns the user-friendly name for a given hash ID."""
    return ASSET_CACHE.get(asset_id, asset_id)

def get_asset_id(name):
    """Returns the hash ID for a given name (case-insensitive)."""
    search_name = name.lower().strip()
    for aid, n in ASSET_CACHE.items():
        if n.lower() == search_name:
            return aid
    return None

def get_asset_zone(asset_id):
    """Returns the zone name for a given hash ID."""
    return ZONE_CACHE.get(asset_id, "Unknown")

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
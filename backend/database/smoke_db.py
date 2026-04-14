import os
import sys
import pandas as pd
import logging

try:
    from database.db_utils import execute_query 
except ImportError:
    logging.error("Failed to import db_utils.")
    def execute_query(*args, **kwargs): return []

logger = logging.getLogger(__name__)



def fetch_smoke_data(asset_id: str, asset_name: str, zone_name: str, days: int = 30):
    """
    Retrieves smoke sensor metrics from the asset_datapoint table for automated background checks.
    """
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
            return pd.DataFrame()
        
        df = pd.DataFrame(results)
        df['sensor_timestamp'] = pd.to_datetime(df['sensor_timestamp'])
        # Add identifying columns for processing loop
        df['asset_name'] = asset_name
        df['zone_name'] = zone_name
        df['asset_id'] = asset_id
        return df
    except Exception as e:
        logger.error(f"Error fetching data for {asset_id}: {e}")
        return pd.DataFrame()

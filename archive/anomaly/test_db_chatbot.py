import sys, os
sys.path.append(os.path.abspath('../backend'))
from database.db_utils import execute_query

res = execute_query("SELECT DISTINCT attribute_name FROM openremote.asset_datapoint WHERE entity_id = '7h8pO3UHm6nTyv42vuQzXi'")
print(res)

res2 = execute_query("SELECT value FROM openremote.asset_datapoint WHERE entity_id = '7h8pO3UHm6nTyv42vuQzXi' LIMIT 1")
print(res2)

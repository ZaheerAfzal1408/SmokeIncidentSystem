import sys, os
sys.path.append(os.path.abspath('backend'))
from database.db_utils import execute_query

res = execute_query("SELECT MIN(timestamp), MAX(timestamp), COUNT(*) FROM openremote.asset_datapoint d WHERE d.entity_id = '7N9LOGb2KLw7czE3TrdiOB'")
print(res)

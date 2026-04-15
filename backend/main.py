import os
import sys
import logging
import pandas as pd
from datetime import datetime
import schedule
import time
import threading

# Add chatbot path to sys so we can import mapped constants
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
chatbot_path = os.path.join(project_root, 'chatbot')
if chatbot_path not in sys.path:
    sys.path.append(chatbot_path)

from asset_mapping import ALL_MAPPINGS
from tools_industrial import analyze_smoke_incident

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(BASE_DIR, "data", "reports")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def process_smoke_sensors():
    logger.info("Processing Smoke Alarms via Industrial Tools...")
    results = []
    
    # Iterate dynamically over zones and rooms defined in ALL_MAPPINGS
    for zone, rooms in ALL_MAPPINGS.items():
        for asset_id, name in rooms.items():
            try:
                # We analyze using the same chatbot tool logic to stay uniform
                res = analyze_smoke_incident(name)
                
                if isinstance(res, list):
                    results.extend(res)
                else:
                    # Provide a "No Data" placeholder so it's visible in reports
                    results.append({
                        "name": f"{name} (No Hardware)",
                        "zone": zone,
                        "status": "No Data",
                        "incident": 0,
                        "latest_temp": 0,
                        "latest_humi": 0,
                        "bat_v": 0,
                        "incident_score": 0,
                        "threshold": 0.05,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
                    logger.warning(f"Insufficient data for {name}: {res}")
            except Exception as e:
                logger.error(f"Error processing smoke alarm {name}: {e}")

    return results

def save_pipeline_results(smoke_results):
    ensure_dir(REPORT_DIR)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if smoke_results:
        df = pd.DataFrame(smoke_results)
        df['report_timestamp'] = now
        path = os.path.join(REPORT_DIR, "smoke_reports.csv")
        
        mode = 'a' if os.path.exists(path) else 'w'
        header = not os.path.exists(path)
        df.to_csv(path, mode=mode, header=header, index=False)
        logger.info(f"Report: Smoke results saved to {path}")

def main():
    logger.info("Executing Primary Smoke Incident Pipeline (Fetch -> Check -> Report)...")
    
    smoke_results = process_smoke_sensors()
    
    # SHOW RESULT
    print("\n" + "="*70)
    print(" SMOKE ALARM INCIDENT PIPELINE SUMMARY REPORT ")
    print("="*70)
    
    print(f"{'Asset Name':<25} | {'Zone':<15} | {'Status':<10} | {'Intense':<8} | {'Max MSE':<8}")
    print("-" * 80)
    for r in smoke_results:
        # Provide fallback values safely
        msename = r.get('incident_score', 0)
        str_mse = f"{float(msename):.4f}" if msename else "N/A"
        intensity = r.get('intensity', 0)
        print(f"{r.get('name', 'N/A'):<25} | {r.get('zone', 'N/A'):<15} | {r.get('status', 'N/A'):<10} | {intensity:<8} | {str_mse:<8}")
        
    print("\n" + "="*80)
    
    # SAVE TO CSV
    save_pipeline_results(smoke_results)
    
    logger.info("Pipeline Execution Complete.")


def run_scheduler():
    """Background loop for automation."""
    logger.info("Scheduler initialized: Running every 3 hours.")
    while True:
        schedule.run_pending()
        time.sleep(10) # Check roughly every 10 seconds

if __name__ == "__main__":
    # 1. Run once immediately on startup
    main()
    
    # 2. Schedule for every 3 hours (Can be modified as needed)
    schedule.every(3).hours.do(main)
    
    # 3. Start scheduler via daemon thread
    scheduler_thread = threading.Thread(target=run_scheduler, daemon=True)
    scheduler_thread.start()
    
    # 4. Keep main thread active for scheduler
    try:
        while True:
            time.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        logger.info("Smoke Pipeline: Shutdown requested.")

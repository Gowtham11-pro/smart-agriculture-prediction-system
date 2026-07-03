import pandas as pd
from sqlalchemy import create_engine
import urllib.parse  # <-- Idhai pudhusa add pannunga
import time

# --- CONFIGURATION ---
DB_USER = "root"
DB_PASSWORD = "Gowtham@2004" # <-- Unga password-ah correct-ah podunga
DB_NAME = "agri_db"
CSV_FILE_PATH = r"D:\crop project\ai\agmarknet_india_historical_prices_2024_2025.csv"
TABLE_NAME = "MarketData"

# 💡 Special characters-ah handle panna encode panrom
safe_password = urllib.parse.quote_plus(DB_PASSWORD)

# Engine line-ah ippo safe_password vachi maathunga
engine = create_engine(f"mysql+mysqlconnector://{DB_USER}:{safe_password}@localhost/{DB_NAME}")

print("🚀 Starting Fast Import Process...")
# ... meedhi code ellam adhe d
start_time = time.time()

try:
    # Batch size 1,00,000 vachukkalam, appo dhaan innum fast-ah aagum
    chunk_size = 100000
    for i, chunk in enumerate(pd.read_csv(CSV_FILE_PATH, chunksize=chunk_size)):
        # if_exists='append' kudunga, aena table already empty-ah irukku
        chunk.to_sql(TABLE_NAME, con=engine, if_exists='append', index=False)
        print(f"✅ Batch {i+1} uploaded... ({ (i+1) * chunk_size } rows processed)")

    end_time = time.time()
    duration = (end_time - start_time) / 60
    print(f"\n🎉 SUCCESS! 1.1 Million records imported in {duration:.2f} minutes.")

except Exception as e:
    print(f"❌ Error: {e}")
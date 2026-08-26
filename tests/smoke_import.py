from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main

assert main.app.title == "NetGuard SIH26145 SOC API"
print("main import ok", len(main.app.routes))

import sys
import uvicorn
import main

if __name__ == "__main__":
    print("Starting NetGuard server on http://127.0.0.1:8000 ...", flush=True)
    uvicorn.run(main.app, host="127.0.0.1", port=8000, log_level="info")

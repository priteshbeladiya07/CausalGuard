"""Start CausalGuard for local development:  python run.py"""
import os

from causalguard import create_app

app = create_app()

if __name__ == "__main__":
    host = os.environ.get("CAUSALGUARD_HOST", "127.0.0.1")
    port = int(os.environ.get("CAUSALGUARD_PORT", "5000"))
    debug = os.environ.get("CAUSALGUARD_DEBUG", "0").lower() in {"1", "true", "yes"}
    print(f"CausalGuard is running at http://{host}:{port}")
    app.run(host=host, port=port, debug=debug, threaded=True, use_reloader=debug)

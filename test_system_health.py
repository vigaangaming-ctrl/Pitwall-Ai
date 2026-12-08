import json
import sys
import time
import urllib.error
import urllib.request
import urllib.parse
import websocket

BACKEND_URL = "http://localhost:8000"
FRONTEND_URL = "http://localhost:3000"
WS_URL = "ws://localhost:8000/ws/live"


def http_get(url: str) -> tuple[int, str]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=10) as response:
            body = response.read().decode("utf-8", errors="replace")
            return response.status, body
    except Exception as exc:
        return 0, str(exc)


def http_post_json(url: str, payload: dict) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            body = response.read().decode("utf-8", errors="replace")
            return response.status, body
    except Exception as exc:
        return 0, str(exc)


def check_backend_health() -> bool:
    status, body = http_get(f"{BACKEND_URL}/api/health")
    if status != 200:
        print(f"[FAIL] Backend health check returned status {status}: {body}")
        return False

    try:
        payload = json.loads(body)
        if payload.get("status") == "online":
            print("[PASS] Backend health endpoint responded with status=online")
            return True
    except Exception:
        pass

    print(f"[FAIL] Health response was not valid JSON or was missing status=online: {body}")
    return False


def check_simulation_endpoint() -> bool:
    sample = {
        "driver_number": 16,
        "starting_compound": "MEDIUM",
        "pit_stops": [
            {"lap": 20, "compound": "HARD"},
            {"lap": 40, "compound": "MEDIUM"},
        ],
    }

    status, body = http_post_json(f"{BACKEND_URL}/api/simulate", sample)
    if status != 200:
        print(f"[FAIL] Simulation endpoint returned status {status}: {body}")
        return False

    try:
        response = json.loads(body)
    except Exception:
        print(f"[FAIL] Simulation response was not valid JSON: {body}")
        return False

    if "simulated_time_seconds" not in response or "blunder_avoided" not in response:
        print(f"[FAIL] Simulation response missing required keys: {response}")
        return False

    print("[PASS] Simulation endpoint returned valid JSON and required fields")
    print(f"      Example result: {json.dumps(response, separators=(',', ':'))}")
    return True


def check_websocket_feed() -> bool:
    received = []
    try:
        ws = websocket.create_connection(WS_URL, timeout=5)
        for _ in range(5):
            message = ws.recv()
            if not message:
                continue
            try:
                packet = json.loads(message)
                received.append(packet)
                print(f"[WS] {packet.get('type')} :: {packet.get('message')}")
            except Exception:
                print(f"[WS] Raw message: {message}")
            if received:
                break
        ws.close()
    except Exception as exc:
        print(f"[FAIL] WebSocket connection failed: {exc}")
        return False

    if not received:
        print("[WARN] No live telemetry packets were received within the connection window.")
        return False

    print(f"[PASS] Received {len(received)} live telemetry packet(s) over WebSocket")
    return True


def check_frontend() -> bool:
    status, body = http_get(FRONTEND_URL)
    if status == 200:
        print("[PASS] Frontend responded with HTTP 200 on http://localhost:3000")
        return True

    print(f"[FAIL] Frontend check returned status {status}: {body}")
    return False


def main() -> int:
    print("=== PITWALL AI SYSTEM HEALTH CHECK ===")
    checks = []
    checks.append(("Backend health", check_backend_health()))
    checks.append(("Simulation API", check_simulation_endpoint()))
    checks.append(("WebSocket feed", check_websocket_feed()))
    checks.append(("Frontend UI", check_frontend()))

    print("\n=== RESULTS ===")
    failed = 0
    for label, result in checks:
        status = "PASS" if result else "FAIL"
        print(f"- {label}: {status}")
        if not result:
            failed += 1

    print(f"\nSummary: {len(checks)-failed}/{len(checks)} checks passed.")
    if failed:
        print("System status: FAIL")
        return 1

    print("System status: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

import requests
import time
import numpy as np
from microgrid_env import MicrogridEnv

# Update with your Pi's IP
PI_URL = "http://192.168.1.36:5000/predict"

print("==========================================================")
print("   SQ-DRL: 5-SCENARIO INTERACTIVE DEMO (HIL)              ")
print("==========================================================")

try:
    env = MicrogridEnv('processed-dataset/data.csv')
    obs, _ = env.reset()
except Exception as e:
    print(f"Error loading environment: {e}"); exit()

print("\n[SCENARIO HOTKEYS]")
print("  [1] -> PEAK SHAVING (Price: Rs.54 | High Load | High SoC)")
print("  [2] -> CHEAP HOARDING (Price: Rs.13 | Low SoC)")
print("  [3] -> SOLAR PRIORITY (High Solar | Price: Rs.25)")
print("  [4] -> SAFETY OVERRIDE (Price: Rs.54 | CRITICAL SoC: 4%)")
print("  [5] -> IDLE STABILITY (Price: Rs.25 | Balanced Load)")
print("  [Enter] -> Continue Normal Simulation | [q] -> Quit\n")

try:
    for hour in range(168):
        cmd = input(f"[Hour {hour:03d}] Enter Command (1-5) or Press Enter: ").lower()
        if cmd == 'q': break
        
        # --- PRE-DEFINED INPUT LOGIC ---
        if cmd == '1':
            # Scenario: Evening Peak, No Solar, High Load, Full Battery
            obs = np.array([0.0/5.0, 4.8/5.0, 0.90, 54.0/54.0], dtype=np.float32)
            print(">> [TEST 1] PEAK SHAVING SCENARIO")
        elif cmd == '2':
            # Scenario: Late Night, No Solar, Low Load, Low Battery, Cheap Price
            obs = np.array([0.0/5.0, 0.5/5.0, 0.15, 13.0/54.0], dtype=np.float32)
            print(">> [TEST 2] CHEAP HOARDING SCENARIO")
        elif cmd == '3':
            # Scenario: Afternoon, High Solar, Battery Charging
            obs = np.array([4.5/5.0, 1.0/5.0, 0.40, 25.0/54.0], dtype=np.float32)
            print(">> [TEST 3] SOLAR PRIORITY SCENARIO")
        elif cmd == '4':
            # Scenario: Peak Price but Battery is EMPTY (Safety Test)
            obs = np.array([0.0/5.0, 4.0/5.0, 0.04, 54.0/54.0], dtype=np.float32)
            print(">> [TEST 4] SAFETY SHIELD OVERRIDE SCENARIO")
        elif cmd == '5':
            # Scenario: Mid-day, Balanced Load/Solar, Normal Price
            obs = np.array([2.0/5.0, 2.0/5.0, 0.60, 25.0/54.0], dtype=np.float32)
            print(">> [TEST 5] IDLE STABILITY SCENARIO")

        # 1. Edge Inference Request
        payload = {"observation": obs.tolist()}
        try:
            start = time.time()
            resp = requests.post(PI_URL, json=payload, timeout=5).json()
            action = resp["action"]
            pi_lat = resp["latency_ms"]
            roundtrip = (time.time() - start) * 1000
        except: print("[!] Connection Error"); break

        # 2. Display Results
        action_map = {0: "⚡ CHARGE", 1: "🔋 DISCHARGE", 2: "⏸️ IDLE"}
        print(f"  INPUT  | Solar:{obs[0]*5:.1f}kW | Load:{obs[1]*5:.1f}kW | SoC:{obs[2]*100:.1f}% | Price:Rs.{obs[3]*54:.2f}")
        print(f"  OUTPUT | Pi Decision: {action_map.get(action)}")
        print(f"  PERF   | Pi Latency: {pi_lat:.2f}ms | Roundtrip: {roundtrip:.2f}ms\n")
        
        # 3. Environment Step
        obs, _, _, _, _ = env.step(action)

except KeyboardInterrupt: pass
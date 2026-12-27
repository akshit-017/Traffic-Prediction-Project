"""
route_optimization.py — Hybrid Predictive + Live Routing Engine
================================================================

Single source of truth for edge weight computation and optimal path finding.
Extracted from app.py to enforce a clean separation of concerns between
Flask routing and the core prediction + pathfinding logic.

Architecture (implements the exact specification):

  1. ML PREDICTIVE BASELINE: The trained HistGradientBoostingRegressor
     predicts base travel time per edge from historic features:
     (hour_of_day, day_of_week, is_peak_hour, distance).
     Output → predicted_time (minutes).

  2. LIVE API OVERLAY (optional): When use_live_api=True, TomTom Traffic
     Flow speeds can override the ML prediction for real-time accuracy.
     When use_live_api=False, this step is skipped entirely.

  3. FLEET FUSION (Anti-Herding): Inflates edge weights to penalize
     routes already used by other active drivers:
         final_weight = predicted_time * (1.15 ** fleet_count)

  4. DIJKSTRA EXECUTION: nx.dijkstra_path(G, src, dst, weight='weight')
     strictly uses final_weight to find the optimal path.

Usage from app.py:
    from route_optimization import compute_weighted_graph, find_optimal_route

    with _fleet_lock:
        counter_snapshot = dict(edge_counters)
    mode_label, fallback = compute_weighted_graph(G, departure, model, ...)
    path, dist, time = find_optimal_route(G, source, destination)
"""

import math
import os
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import networkx as nx
import numpy as np

# ── Constants ────────────────────────────────────────────────────────
IST = timezone(timedelta(hours=5, minutes=30))

# ── Realistic Bengaluru speed profiles (km/h) ───────────────────────
# Based on Bengaluru Traffic Police / Google Maps data
SPEED_PROFILES = {
    # hour_range: (weekday_speed, saturday_speed, sunday_speed)
    "night":      (35, 38, 41),   # 22:00 – 06:00
    "early_am":   (30, 36, 40),   # 06:00 – 08:00
    "morning_pk": (14, 26, 32),   # 08:00 – 11:30  (heavy weekday congestion)
    "midday":     (22, 29, 34),   # 11:30 – 16:00
    "evening_pk": (12, 24, 30),   # 17:00 – 20:30  (worst weekday congestion)
    "late_eve":   (25, 31, 35),   # 20:30 – 22:00
    "pre_pk":     (18, 27, 32),   # 16:00 – 17:00
}


# =====================================================================
# HELPER FUNCTIONS
# =====================================================================

def get_speed_for_time(hour: float, is_weekend: bool, day_of_week: int = None) -> float:
    """Return realistic average speed (km/h) for hour of day and weekday/Sat/Sun."""
    if day_of_week == 6:
        idx = 2  # Sunday (lightest)
    elif day_of_week == 5 or is_weekend:
        idx = 1  # Saturday / generic weekend
    else:
        idx = 0  # Weekday
    if hour < 6:
        return SPEED_PROFILES["night"][idx]
    elif hour < 8:
        return SPEED_PROFILES["early_am"][idx]
    elif hour < 11.5:
        return SPEED_PROFILES["morning_pk"][idx]
    elif hour < 16:
        return SPEED_PROFILES["midday"][idx]
    elif hour < 17:
        return SPEED_PROFILES["pre_pk"][idx]
    elif hour < 20.5:
        return SPEED_PROFILES["evening_pk"][idx]
    elif hour < 22:
        return SPEED_PROFILES["late_eve"][idx]
    else:
        return SPEED_PROFILES["night"][idx]


def is_peak_hour(hour: float, day_of_week: int = None) -> int:
    """Return 1 if weekday hour falls within morning (08-11:30) or evening (17-20:30) peak."""
    if day_of_week is not None and day_of_week >= 5:
        return 0
    return int((8 <= hour < 11.5) or (17 <= hour < 20.5))


def _stable_hash(value: str) -> int:
    """Deterministic hash across Python restarts (replaces salted built-in hash())."""
    return zlib.crc32(str(value).encode("utf-8")) & 0xFFFFFFFF


def _stable_edge_variation(u: str, v: str) -> float:
    """Deterministic symmetric per-edge variation in [0.92, 1.08]."""
    a, b = sorted((str(u), str(v)))
    edge_hash = (_stable_hash(f"{a}||{b}") % 10000) / 10000.0
    return 0.92 + edge_hash * 0.16


def _query_tomtom_speed(lat: float, lng: float, api_key: str):
    """
    Query TomTom Traffic Flow API for current speed at a coordinate.
    Returns (speed_kmh, free_flow_speed_kmh) or None on failure.
    """
    if not api_key:
        return None

    try:
        import requests
        url = (
            f"https://api.tomtom.com/traffic/services/4/flowSegmentData"
            f"/absolute/10/json"
            f"?point={lat},{lng}"
            f"&key={api_key}"
        )
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        flow = data.get("flowSegmentData", {})
        speed = flow.get("currentSpeed")
        free_flow = flow.get("freeFlowSpeed", speed)
        if speed is not None:
            speed_f = float(speed)
            ff_f = float(free_flow) if free_flow is not None else speed_f
            if math.isfinite(speed_f) and speed_f > 0:
                if not (math.isfinite(ff_f) and ff_f > 0):
                    ff_f = speed_f
                return (speed_f, ff_f)
    except Exception as e:
        print(f"[TOMTOM FALLBACK] API timeout or key failure: {e}. Falling back to ML.")
        return None
    return None


# =====================================================================
# ML PREDICTION — The Historic Core (Spec §1)
# =====================================================================

def _ensure_single_threaded_inference(ml_model) -> None:
    """Force n_jobs=1 on tree ensembles at inference to prevent thread contention."""
    if ml_model is None:
        return
    target = ml_model
    if hasattr(ml_model, "named_steps"):
        reg = ml_model.named_steps.get("regressor")
        if reg is not None:
            target = reg
    if getattr(target, "n_jobs", None) not in (None, 1):
        target.n_jobs = 1


def _heuristic_edge_time(u: str, v: str, dist_km: float, base_speed: float) -> float:
    """Deterministic speed-profile fallback travel time (minutes) for one edge."""
    effective_speed = max(5.0, base_speed)
    variation = _stable_edge_variation(u, v)
    predicted_time = (dist_km / effective_speed) * 60.0 * variation
    return max(0.5, predicted_time)


def _build_edge_feature_row(
    model_feature_names: list,
    u: str,
    v: str,
    dist_km: float,
    hour_of_day: float,
    day_of_week: int,
    is_peak: int,
    base_speed: float,
) -> dict:
    """Build one feature dictionary matching the trained model schema."""
    if model_feature_names is not None:
        row = {}
        for col in model_feature_names:
            if col == "hour_of_day":
                row[col] = hour_of_day
            elif col == "day_of_week":
                row[col] = day_of_week
            elif col == "is_peak_hour":
                row[col] = is_peak
            elif col == "sourceid":
                row[col] = _stable_hash(u) % 10000
            elif col == "dstid":
                row[col] = _stable_hash(v) % 10000
            elif col == "geometric_mean_travel_time":
                row[col] = (dist_km / max(base_speed, 5)) * 3600
            elif col in ("standard_deviation_travel_time",
                         "geometric_standard_deviation_travel_time"):
                row[col] = 0.0
            else:
                row[col] = 0.0
        return row

    return {
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "is_peak_hour": is_peak,
        "sourceid": _stable_hash(u) % 10000,
        "dstid": _stable_hash(v) % 10000,
        "standard_deviation_travel_time": 0.0,
        "geometric_mean_travel_time": (dist_km / max(base_speed, 5)) * 3600,
        "geometric_standard_deviation_travel_time": 0.0,
    }


def _finalize_predicted_time(raw_time: float, u: str, v: str, dist_km: float) -> float:
    """Validate, bound, and apply symmetric per-edge variation to a model prediction."""
    if not math.isfinite(raw_time):
        raise ValueError(f"Non-finite model prediction: {raw_time}")
    min_time = (dist_km / 80.0) * 60.0   # 80 km/h upper speed bound
    max_time = (dist_km / 3.0) * 60.0    # 3 km/h lower bound (crawl)
    bounded = max(min_time, min(max_time, raw_time))
    return max(0.5, bounded * _stable_edge_variation(u, v))


def predict_edge_travel_time(
    ml_model,
    model_feature_names: list,
    u: str,
    v: str,
    dist_km: float,
    hour_of_day: float,
    day_of_week: int,
    is_peak: int,
    base_speed: float,
) -> float:
    """
    Predict travel time (minutes) for a single edge.

    Uses the trained ML model when available, falling back to a realistic
    speed-profile heuristic when the ML model is None or prediction fails.
    """
    import pandas as pd

    if ml_model is None:
        return _heuristic_edge_time(u, v, dist_km, base_speed)

    try:
        _ensure_single_threaded_inference(ml_model)
        row = _build_edge_feature_row(
            model_feature_names, u, v, dist_km,
            hour_of_day, day_of_week, is_peak, base_speed,
        )
        df = pd.DataFrame([row])
        predicted_time = float(ml_model.predict(df)[0])
        return _finalize_predicted_time(predicted_time, u, v, dist_km)
    except Exception as e:
        print(f"[ML] Prediction failed for {u}->{v}: {e}")
        effective_speed = max(5.0, base_speed)
        return max(0.5, (dist_km / effective_speed) * 60.0)


# =====================================================================
# UNIFIED WEIGHT COMPUTATION PIPELINE (Spec §1 + §2 in one loop)
# =====================================================================

def compute_weighted_graph(
    graph: nx.Graph,
    departure: datetime,
    ml_model,
    model_feature_names: list,
    edge_counter_snapshot: dict,
    use_live_api: bool = False,
    tomtom_api_key: str = None,
) -> tuple:
    """
    Assign edge weights using the hybrid predictive + live architecture.

    For EACH edge in the graph (single loop):
      1. predicted_time <- ML model output (or heuristic fallback)
      2. If use_live_api=True, try TomTom live speed override
      3. final_weight = predicted_time * (1.15 ** fleet_count)  <- ANTI-HERDING
      4. Assign final_weight as edge['weight'] for Dijkstra

    Args:
        graph: NetworkX graph (modified IN-PLACE with new weights)
        departure: IST datetime for temporal feature extraction
        ml_model: Trained sklearn pipeline (HistGradientBoostingRegressor) or None
        model_feature_names: Feature columns from the model's preprocessor
        edge_counter_snapshot: THREAD-SAFE copy of edge_counters dict.
                               Must be snapshotted under threading.Lock()
                               BEFORE calling this function (Spec S2).
        use_live_api: Master toggle -- False bypasses TomTom entirely (Spec S1)
        tomtom_api_key: TomTom API key (required when use_live_api=True)

    Returns:
        (mode_label: str, fallback_triggered: bool)
    """
    # ── Extract temporal features from departure time ────────────────
    hour_of_day = departure.hour + departure.minute / 60.0
    day_of_week = departure.weekday()
    is_weekend = day_of_week >= 5
    is_peak = is_peak_hour(hour_of_day, day_of_week)
    base_speed = get_speed_for_time(hour_of_day, is_weekend, day_of_week)
    free_flow_speed = get_speed_for_time(3, False)  # 3 AM = free flow reference

    fallback_triggered = False
    live_hits = 0

    # ── Optional concurrent/async TomTom Live API lookup ─────────────
    # Deduplicate undirected midpoints so directed pairs (u->v, v->u)
    # share one HTTP call per road segment.
    live_speed_by_pair = {}
    if use_live_api and tomtom_api_key:
        unique_midpoints = {}
        for u, v in graph.edges():
            pair_key = tuple(sorted((u, v)))
            if pair_key not in unique_midpoints:
                u_data = graph.nodes[u]
                v_data = graph.nodes[v]
                unique_midpoints[pair_key] = (
                    (u_data["lat"] + v_data["lat"]) / 2.0,
                    (u_data["lng"] + v_data["lng"]) / 2.0,
                )

        items = list(unique_midpoints.items())
        consecutive_failures = 0
        batch_size = 8
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            for start in range(0, len(items), batch_size):
                batch = items[start:start + batch_size]
                futures = {
                    pool.submit(_query_tomtom_speed, lat, lng, tomtom_api_key): pair_key
                    for pair_key, (lat, lng) in batch
                }
                for fut in as_completed(futures):
                    pair_key = futures[fut]
                    try:
                        res = fut.result()
                    except Exception:
                        res = None
                    if res is not None:
                        live_speed_by_pair[pair_key] = res
                        consecutive_failures = 0
                    else:
                        fallback_triggered = True
                        consecutive_failures += 1
                if consecutive_failures >= 3 and not live_speed_by_pair:
                    fallback_triggered = True
                    print("[TOMTOM FALLBACK] Circuit breaker tripped after 3 consecutive failures.")
                    break
    elif use_live_api:
        fallback_triggered = True

    # ── STEP 1: Batched ML prediction for all edges in one call ──────
    edges_list = list(graph.edges(data=True))
    predicted_times = None
    if ml_model is not None and edges_list:
        try:
            import pandas as pd

            _ensure_single_threaded_inference(ml_model)
            rows = [
                _build_edge_feature_row(
                    model_feature_names, u, v, data.get("distance_km", 1.0),
                    hour_of_day, day_of_week, is_peak, base_speed,
                )
                for u, v, data in edges_list
            ]
            df_batch = pd.DataFrame(rows)
            raw_preds = ml_model.predict(df_batch)
            predicted_times = [
                _finalize_predicted_time(float(raw_preds[i]), u, v, data.get("distance_km", 1.0))
                for i, (u, v, data) in enumerate(edges_list)
            ]
        except Exception as e:
            print(f"[ML] Batched prediction failed, falling back per-edge: {e}")
            predicted_times = None

    # ═════════════════════════════════════════════════════════════════
    # SINGLE WEIGHT COMPUTATION LOOP (Spec S1 + S2 merged)
    # For each edge: ML prediction -> optional live override -> fleet fusion
    # ═════════════════════════════════════════════════════════════════
    for idx, (u, v, data) in enumerate(edges_list):
        dist_km = data.get("distance_km", 1.0)

        # STEP 1: ML PREDICTIVE BASELINE (The Historic Core)
        if predicted_times is not None:
            predicted_time = predicted_times[idx]
        else:
            predicted_time = predict_edge_travel_time(
                ml_model, model_feature_names,
                u, v, dist_km,
                hour_of_day, day_of_week, is_peak, base_speed,
            )

        # STEP 1b: LIVE API OVERRIDE (from concurrent TomTom results)
        if use_live_api:
            live_result = live_speed_by_pair.get(tuple(sorted((u, v))))
            if live_result is not None:
                speed_kmh, _ = live_result
                predicted_time = (dist_km / speed_kmh) * 60.0  # Override ML
                live_hits += 1
            else:
                fallback_triggered = True

        # ── Congestion multiplier for segment color rendering ────────
        if dist_km > 0 and predicted_time > 0:
            predicted_speed = dist_km / (predicted_time / 60.0)
            congestion = free_flow_speed / max(predicted_speed, 1.0)
        else:
            congestion = 1.0

        # ────────────────────────────────────────────────────────────
        # STEP 2: FLEET FUSION & LOAD BALANCING (Anti-Herding Math)
        # ────────────────────────────────────────────────────────────
        # Securely access the edge_counters via the THREAD-SAFE snapshot
        # (the snapshot was taken under threading.Lock() before this loop).
        #
        # Retrieve the number of active drivers on this edge:
        #   fleet_count = edge_counters.get(edge_id, 0)
        #
        # Apply the EXACT fusion equation to inflate congested routes:
        #   final_weight = predicted_time * (1.15 ** fleet_count)
        #
        # This exponential penalty makes already-congested routes
        # progressively more expensive for subsequent drivers,
        # distributing fleet load across alternative paths.
        # ────────────────────────────────────────────────────────────
        edge_id = (u, v)
        fleet_count = edge_counter_snapshot.get(edge_id, 0)
        fleet_count += edge_counter_snapshot.get((v, u), 0)  # undirected graph

        # ═══════════════════════════════════════════════════════════
        # THE FUSION EQUATION: ML output * fleet penalty
        #   predicted_time  = ML model output (or heuristic fallback)
        #   fleet_count     = edge_counters.get(edge_id, 0)
        #   final_weight    = predicted_time * (1.15 ** fleet_count)
        # ═══════════════════════════════════════════════════════════
        final_weight = predicted_time * (1.15 ** fleet_count)

        # ────────────────────────────────────────────────────────────
        # STEP 3: ASSIGN final_weight AS THE EDGE 'weight' ATTRIBUTE
        # ────────────────────────────────────────────────────────────
        # Dijkstra (nx.dijkstra_path) will use exactly this value
        # via weight='weight' to determine the optimal route.
        # ────────────────────────────────────────────────────────────
        data["weight"] = round(max(0.3, final_weight), 2)
        data["congestion_multiplier"] = round(max(1.0, min(3.0, congestion)), 2)

    # ── Build mode label for the response ────────────────────────────
    if use_live_api and live_hits > 0:
        mode_label = "TomTom Live Traffic"
        if fallback_triggered:
            mode_label += " + ML Fallback"
    elif ml_model is not None:
        if hasattr(ml_model, "named_steps"):
            reg = ml_model.named_steps.get("regressor")
            model_name = type(reg).__name__ if reg else "ML Model"
        else:
            model_name = type(ml_model).__name__
        mode_label = f"{model_name} Historical Model"
    else:
        mode_label = "Speed Profile Heuristic"
        fallback_triggered = True

    return mode_label, fallback_triggered


# =====================================================================
# DIJKSTRA EXECUTION (Spec §3)
# =====================================================================

def find_optimal_route(graph: nx.Graph, source: str, destination: str):
    """
    Execute nx.dijkstra_path(G, source, target, weight='weight')
    strictly using the final_weight values assigned by compute_weighted_graph().

    The 'weight' attribute on each edge contains:
        final_weight = predicted_time * (1.15 ** fleet_count)

    Returns:
        (path: list[str], total_distance_km: float, travel_time_min: int)
        or (None, 0, 0) if no path exists.
    """
    try:
        # ── Dijkstra strictly uses 'weight' = final_weight ───────────
        path = nx.dijkstra_path(graph, source, destination, weight="weight")
        travel_time = nx.dijkstra_path_length(
            graph, source, destination, weight="weight"
        )
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None, 0, 0

    # Sum physical distances along the optimal path
    total_dist = sum(
        graph.edges[path[i], path[i + 1]].get("distance_km", 0)
        for i in range(len(path) - 1)
    )

    return path, round(total_dist, 1), round(travel_time)

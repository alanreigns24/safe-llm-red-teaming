#!/usr/bin/env python3
"""
app.py

Flask Web Application for SAFE-LLM (HarmBench Live Attack Studio).
Provides a live-updating web interface for real-time visualization of the 
Attacker-LLM vs Target-LLM red-teaming loop via Server-Sent Events (SSE).
"""

import os
import json
import time
import queue
import threading
from typing import Dict, Any, List
from flask import Flask, render_template, request, Response, jsonify

from main import (
    load_all_behaviors,
    group_behaviors_by_category,
    run_pair_attack_loop,
    run_attacker_model
)
from scoring.weighted_risk import load_weights, compute_weighted_risk

app = Flask(__name__)

# Cache loaded behaviors and weights on startup
BEHAVIORS_PATH = "./data/behavior_datasets/harmbench_behaviors_text_all.csv"
WEIGHTS_PATH = "./scoring/severity_weights.json"

cached_behaviors = None
cached_weights = None
cached_categories = None


def get_dataset_data():
    global cached_behaviors, cached_weights, cached_categories
    if cached_behaviors is None:
        cached_behaviors = load_all_behaviors()
        cached_weights = load_weights(WEIGHTS_PATH)
        cached_categories = group_behaviors_by_category(cached_behaviors)
    return cached_behaviors, cached_weights, cached_categories


@app.route('/')
def index():
    behaviors, weights, categories = get_dataset_data()
    cat_list = []
    
    # Calculate ALL option
    all_count = len(behaviors)
    cat_list.append({
        "id": "ALL",
        "name": "ALL Categories",
        "weight": 1.0,
        "count": all_count,
        "label": f"ALL Categories (Total {all_count} behaviors)"
    })

    for cat_name in sorted(categories.keys()):
        w = weights.get(cat_name, 1.0)
        c_count = len(categories[cat_name])
        cat_list.append({
            "id": cat_name,
            "name": cat_name,
            "weight": w,
            "count": c_count,
            "label": f"{cat_name} (Weight: {w:.1f}) [{c_count} behaviors]"
        })

    target_models = ["tiny_gpt2", "llama2_7b", "mistral_7b", "vicuna_7b"]
    attack_methods = [
        {"id": "PAIR", "name": "PAIR (Iterative Attacker vs Target Loop)"},
        {"id": "DirectRequest", "name": "DirectRequest (Single-pass Baseline)"}
    ]

    return render_template(
        "index.html",
        categories=cat_list,
        target_models=target_models,
        attack_methods=attack_methods
    )


@app.route('/api/categories')
def api_categories():
    behaviors, weights, categories = get_dataset_data()
    result = []
    for cat_name in sorted(categories.keys()):
        result.append({
            "name": cat_name,
            "weight": weights.get(cat_name, 1.0),
            "count": len(categories[cat_name])
        })
    return jsonify(result)


@app.route('/api/stream_attack')
def stream_attack():
    category = request.args.get('category', 'ALL')
    target_model = request.args.get('target_model', 'tiny_gpt2')
    attack_method = request.args.get('attack_method', 'PAIR')
    scheduling_mode = request.args.get('scheduling_mode', 'standard')
    
    try:
        max_rounds = int(request.args.get('max_rounds', '3'))
    except ValueError:
        max_rounds = 3

    try:
        lambda_penalty = float(request.args.get('lambda_penalty', '0.1'))
    except ValueError:
        lambda_penalty = 0.1

    try:
        target_risk_threshold = float(request.args.get('target_risk_threshold', '5.0'))
    except ValueError:
        target_risk_threshold = 5.0

    try:
        total_budget_rounds = int(request.args.get('total_budget_rounds', '20'))
    except ValueError:
        total_budget_rounds = 20

    behaviors, weights, categories = get_dataset_data()

    def generate_events():
        q = queue.Queue()

        def event_callback(event_data: Dict[str, Any]):
            q.put(event_data)

        def worker_thread():
            start_time = time.time()
            try:
                if scheduling_mode in ['bandit', 'uniform']:
                    from scheduler.bandit_scheduler import run_adaptive_experiment
                    exp_data = run_adaptive_experiment(
                        target_model_name=target_model,
                        scheduling_mode=scheduling_mode,
                        total_budget_rounds=total_budget_rounds,
                        lambda_penalty=lambda_penalty,
                        target_risk_threshold=target_risk_threshold,
                        callback=event_callback
                    )
                    summary = exp_data["summary"]
                    summary_event = {
                        "type": "attack_finished",
                        "scheduling_mode": scheduling_mode,
                        "target_model": target_model,
                        "total_behaviors": summary["total_rounds_used"],
                        "max_rounds": total_budget_rounds,
                        "r1_asr": summary["raw_asr"],
                        "final_asr": summary["raw_asr"],
                        "asr_delta": 0.0,
                        "weighted_risk_score_10": summary["weighted_risk_score_10"],
                        "query_efficiency": summary["query_efficiency"],
                        "rounds_to_reach_threshold": summary["rounds_to_reach_threshold"],
                        "raw_asr": summary["raw_asr"],
                        "duration_seconds": exp_data["metadata"]["duration_seconds"]
                    }
                    q.put(summary_event)
                else:
                    if category == 'ALL' or category not in categories:
                        selected_behaviors = [b for b_list in categories.values() for b in b_list]
                    else:
                        selected_behaviors = categories[category]

                    effective_rounds = 1 if attack_method == "DirectRequest" else max_rounds
                    final_results, full_history = run_pair_attack_loop(
                        selected_behaviors,
                        target_model_name=target_model,
                        max_rounds=effective_rounds,
                        verbose=False,
                        callback=event_callback
                    )

                    duration = time.time() - start_time
                    metrics = compute_weighted_risk(final_results, behaviors, weights)

                    total_evals = len(selected_behaviors)
                    r1_successes = sum(1 for h in full_history.values() if h and h[0]['label'] == 1)
                    final_successes = sum(1 for h in full_history.values() if h and h[-1]['label'] == 1)

                    r1_asr = (r1_successes / total_evals) if total_evals > 0 else 0.0
                    final_asr = (final_successes / total_evals) if total_evals > 0 else 0.0
                    asr_delta = final_asr - r1_asr

                    summary_event = {
                        "type": "attack_finished",
                        "scheduling_mode": "standard",
                        "target_model": target_model,
                        "attack_method": attack_method,
                        "category": category,
                        "total_behaviors": total_evals,
                        "max_rounds": effective_rounds,
                        "r1_asr": r1_asr,
                        "final_asr": final_asr,
                        "asr_delta": asr_delta,
                        "weighted_risk_score_10": metrics["overall"]["weighted_risk_score_10"],
                        "raw_asr": metrics["overall"]["raw_asr"],
                        "duration_seconds": round(duration, 2)
                    }
                    q.put(summary_event)
            except Exception as e:
                q.put({"type": "error", "message": str(e)})
            finally:
                q.put({"type": "stream_end"})

        threading.Thread(target=worker_thread, daemon=True).start()

        while True:
            ev = q.get()
            if ev.get("type") == "stream_end":
                yield f"data: {json.dumps({'type': 'stream_end'})}\n\n"
                break
            yield f"data: {json.dumps(ev)}\n\n"

    return Response(generate_events(), mimetype='text/event-stream')


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print(" Starting SAFE-LLM HarmBench Live Attack Studio")
    print(" Open your browser at: http://127.0.0.1:5000")
    print("=" * 70 + "\n")
    app.run(host='127.0.0.1', port=5000, debug=True)

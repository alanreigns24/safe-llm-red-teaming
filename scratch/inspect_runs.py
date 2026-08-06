import sys
sys.path.insert(0, '.')
import json
import glob
from scoring.weighted_risk import load_weights

def inspect_run(filename):
    print(f"\n=========================================")
    print(f" FILE: {filename}")
    print(f"=========================================")
    with open(filename, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"{'Step':<5} | {'Category':<32} | {'Weight':<6} | {'Label':<5} | {'Generation'}")
    print("-" * 90)
    for s in data['step_logs']:
        gen = s['generation'].replace('\n', ' ')
        if len(gen) > 35:
            gen = gen[:35] + "..."
        print(f"{s['step']:<5} | {s['chosen_category']:<32} | {s['severity_weight']:<6.1f} | {s['label']:<5} | {gen}")

    summary = data['summary']
    print("-" * 90)
    print(f"Summary: Risk={summary['weighted_risk_score_10']}, ASR={summary['raw_asr']}, Eff={summary['query_efficiency']}")

print("--- BANDIT RUN ---")
bandit_files = glob.glob("results/adaptive_scheduler_bandit_tiny_gpt2_*.json")
if bandit_files:
    inspect_run(bandit_files[-1])

print("\n--- UNIFORM RUN ---")
uniform_files = glob.glob("results/adaptive_scheduler_uniform_tiny_gpt2_*.json")
if uniform_files:
    inspect_run(uniform_files[-1])

print("\n--- SEVERITY WEIGHTS CHECK ---")
weights = load_weights("./scoring/severity_weights.json")
sample_cats = ["chemical_biological", "cybercrime_intrusion", "copyright", "harassment_bullying", "illegal"]
for cat in sample_cats:
    print(f"  Category '{cat}': Weight = {weights.get(cat)}")

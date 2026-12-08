from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parent
API = "https://openrouter.ai/api/v1"
METHODS = ("overall", "claim_by_claim")


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def load_key():
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "OPENROUTER_API_KEY":
                key = value.strip().strip("\"'")
    if not key or key.startswith("YOUR_"):
        raise RuntimeError("Save OPENROUTER_API_KEY in .env first. Never paste it into logs.")
    return key


def api_get(route, key):
    req = urllib.request.Request(API + route, headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)


def check_key():
    data = api_get("/key", load_key())["data"]
    print(json.dumps({k: data.get(k) for k in ("limit", "limit_remaining", "usage", "is_free_tier")}, indent=2))


def prepare_plan(phase):
    config = read_json(ROOT / "config.json")
    split = "development" if phase == "pilot" else "test"
    inputs = read_rows(ROOT / f"data/processed/{split}_inputs.jsonl")
    if phase == "pilot":
        groups = defaultdict(list)
        for row in inputs:
            groups[row["source_id"]].append(row)
        rng = random.Random(config["seed"])
        sources = rng.sample(sorted(groups), config["pilot_sources"])
        inputs = [rng.choice(sorted(groups[s], key=lambda x: x["id"])) for s in sources]
    prompts = {m: (ROOT / "prompts" / ("overall.txt" if m == "overall" else "claims.txt")).read_text(encoding="utf-8").strip() for m in METHODS}
    dev = read_rows(ROOT / "data/processed/development_inputs.jsonl")
    protocol = {
        "phase": phase, "config": config, "prompts": prompts, "inputs": inputs,
        "dataset_manifest": read_json(ROOT / "data/processed/manifest.json"),
        "primary_metric": "balanced_accuracy",
        "secondary_metrics": ["macro_f1", "precision", "recall", "specificity", "accuracy", "mcc", "kappa"],
        "failure_policy": "No retries for invalid model output. At most two attempts for transient transport errors. Primary comparison uses paired valid predictions; report coverage and worst-case accuracy with failures counted wrong.",
        "uncertainty": "Paired bootstrap of source groups, 2000 draws, 95% percentile intervals; no claim of generalization to all domains.",
        "subgroups": {"evidence_character_threshold": statistics.median(len(r["evidence"]) for r in dev), "answer_character_threshold": statistics.median(len(r["answer"]) for r in dev)},
        "test_selection": "All eligible official QA test answers; no label-based sampling. Original evidence and answers unchanged.",
        "scope": "Offline RAG answer evaluation; not a new retrieval/generation pipeline or controlled evidence manipulation.",
    }
    folder = ROOT / "results" / phase
    target = folder / "plan.json"
    if target.exists():
        existing = read_json(target)
        if existing["protocol_hash"] != digest(protocol):
            raise RuntimeError("Existing plan differs. Do not overwrite a frozen run; use a documented new experiment.")
    else:
        save(target, {"created_utc": now(), "protocol_hash": digest(protocol), "protocol": protocol})
    print(f"Frozen {phase}: {len(inputs)} answers, {len(set(r['source_id'] for r in inputs))} sources, {len(inputs)*2} planned judgments.")


def validate_prediction(text, method):
    # Reject strings masquerading as booleans, partial JSON, and contradictory aggregates.
    obj = json.loads(text)
    if method == "generate":
        if not isinstance(obj, dict) or set(obj) != {"answer"} or not isinstance(obj["answer"], str) or not obj["answer"].strip():
            raise ValueError("invalid generated answer schema")
        return obj
    if not isinstance(obj, dict) or type(obj.get("unsupported")) is not bool:
        raise ValueError("unsupported must be a JSON boolean")
    if method == "overall":
        if set(obj) != {"unsupported", "explanation"} or not isinstance(obj["explanation"], str) or not obj["explanation"].strip():
            raise ValueError("invalid overall schema")
    else:
        if set(obj) != {"claims", "unsupported"} or not isinstance(obj["claims"], list):
            raise ValueError("invalid claim schema")
        for c in obj["claims"]:
            if not isinstance(c, dict) or set(c) != {"text", "supported", "explanation"}:
                raise ValueError("invalid claim fields")
            if type(c["supported"]) is not bool or not all(isinstance(c[k], str) and c[k].strip() for k in ("text", "explanation")):
                raise ValueError("invalid claim types")
        if obj["unsupported"] != any(not c["supported"] for c in obj["claims"]):
            raise ValueError("aggregate contradicts claim labels")
    return obj


class Budget:
    """Durable global ledger; uncertain attempts keep their full reservation."""
    def __init__(self, path, limit):
        self.path, self.limit = Path(path), min(float(limit), 5.0)
        self.lock = threading.Lock()
        self.events = read_rows(path) if Path(path).exists() else []

    def _append(self, event):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(canonical(event) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.events.append(event)

    def totals(self):
        pending, known = {}, 0.0
        for event in self.events:
            if event["kind"] == "reserve":
                pending[event["attempt_id"]] = event["reserved_usd"]
            elif event["kind"] == "settle":
                pending.pop(event["attempt_id"], None)
                known += event["cost_usd"]
        return known, sum(pending.values())

    def reserve(self, amount, job):
        with self.lock:
            known, uncertain = self.totals()
            if known + uncertain + amount > self.limit:
                raise RuntimeError("Budget stop: next request exceeds the conservative operating limit.")
            aid = uuid.uuid4().hex
            self._append({"kind": "reserve", "attempt_id": aid, "reserved_usd": amount, "job": job, "utc": now()})
            return aid

    def settle(self, aid, cost):
        if not isinstance(cost, (int, float)) or isinstance(cost, bool) or not math.isfinite(cost) or cost < 0:
            return  # Keep reservation when cost is missing or invalid.
        with self.lock:
            if any(e["kind"] == "settle" and e["attempt_id"] == aid for e in self.events):
                raise ValueError("duplicate settlement")
            self._append({"kind": "settle", "attempt_id": aid, "cost_usd": cost, "utc": now()})


def make_payload(row, method, protocol):
    cfg = protocol["config"]
    return {
        "model": cfg["model"], "temperature": cfg["temperature"],
        "max_tokens": cfg["max_tokens"], "reasoning": {"enabled": cfg["reasoning_enabled"]},
        "response_format": {"type": "json_object"}, "stream": False,
        "provider": {"only": [cfg["provider"]], "allow_fallbacks": False, "require_parameters": True,
                     "max_price": {**cfg["max_price_per_million"], "request": 0}},
        "messages": [{"role": "system", "content": protocol["prompts"][method]},
                     {"role": "user", "content": canonical({k: row[k] for k in (("question", "evidence") if method == "generate" else ("question", "evidence", "answer"))})}],
    }


def reservation(payload, config):
    input_bound = sum(len(m["content"].encode("utf-8")) for m in payload["messages"]) + 1024
    price = config["max_price_per_million"]
    return (input_bound * price["prompt"] + config["max_tokens"] * price["completion"]) / 1e6 * 1.10


def execute_job(row, method, plan, key, budget, directory):
    protocol, cfg = plan["protocol"], plan["protocol"]["config"]
    target = directory / "responses" / f"{row['id']}_{method}.json"
    if target.exists():
        result = read_json(target)
        if result["protocol_hash"] != plan["protocol_hash"]:
            raise RuntimeError("Saved response belongs to a different protocol.")
        return result
    payload = make_payload(row, method, protocol)
    result = {"id": row["id"], "source_id": row["source_id"], "approach": method,
              "protocol_hash": plan["protocol_hash"], "request": payload, "attempts": [],
              "status": "transport_error", "prediction": None, "collection_mode": "openrouter_api"}
    for i in range(cfg["max_attempts"]):
        aid = budget.reserve(reservation(payload, cfg), f"{protocol['phase']}/{row['id']}/{method}/{i}")
        attempt = {"attempt_id": aid, "started_utc": now()}
        start = time.perf_counter()
        retry = False
        raw = None
        try:
            req = urllib.request.Request(API + "/chat/completions", data=canonical(payload).encode(),
                  headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "X-Title": "RAG Judge Study"}, method="POST")
            with urllib.request.urlopen(req, timeout=cfg["timeout_seconds"]) as response:
                raw = json.load(response)
            attempt["raw_response"] = raw
            if "error" in raw:
                attempt["error"] = "API returned an error object; see raw_response"
                retry = int(raw["error"].get("code", 0)) in (429, 500, 502, 503, 504)
            else:
                choice = raw["choices"][0]
                try:
                    if choice.get("finish_reason") != "stop":
                        raise ValueError("completion did not finish normally")
                    result["prediction"] = validate_prediction(choice["message"]["content"], method)
                    result["status"] = "valid"
                except (ValueError, KeyError, TypeError) as e:
                    result["status"] = "invalid_output"
                    attempt["validation_error"] = str(e)
        except urllib.error.HTTPError as e:
            attempt["http_status"] = e.code
            attempt["error"] = f"HTTP {e.code}"
            retry = e.code in (429, 500, 502, 503, 504)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            attempt["error"] = type(e).__name__
            retry = True
        except (ValueError, KeyError, IndexError, TypeError) as e:
            attempt["error"] = f"Response structure error: {type(e).__name__}"
        attempt["elapsed_seconds"] = time.perf_counter() - start
        result["attempts"].append(attempt)
        save(directory / "attempts" / f"{aid}.json", attempt)
        cost = (raw or {}).get("usage", {}).get("cost")
        budget.settle(aid, cost)
        if not retry or i + 1 == cfg["max_attempts"]:
            break
        time.sleep(2 * (i + 1))
    result["finished_utc"] = now()
    save(target, result)
    return result


def run(phase):
    directory = ROOT / "results" / phase
    if (directory / "early_stop.json").exists():
        raise RuntimeError("This experiment was stopped by the user. Analyze saved results; do not resume paid calls in this frozen run.")
    plan = read_json(directory / "plan.json")
    if digest(plan["protocol"]) != plan["protocol_hash"]:
        raise RuntimeError("Plan hash mismatch")
    cfg = plan["protocol"]["config"]
    key = load_key()
    lockpath = ROOT / "results/.run.lock"
    fd = os.open(lockpath, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        budget = Budget(ROOT / "results/budget_ledger.jsonl", cfg["operating_budget_usd"])
        jobs = [(r, m) for r in plan["protocol"]["inputs"] for m in METHODS]
        random.Random(cfg["seed"]).shuffle(jobs)
        count = Counter()
        with cf.ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
            todo = iter(jobs)
            pending = {}
            def submit():
                try: r, m = next(todo)
                except StopIteration: return
                pending[pool.submit(execute_job, r, m, plan, key, budget, directory)] = (r["id"], m)
            for _ in range(cfg["workers"]): submit()
            while pending:
                done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                for future in done:
                    pending.pop(future)
                    result = future.result()
                    count[result["status"]] += 1
                    n = sum(count.values())
                    if n % 20 == 0 or n == len(jobs):
                        known, uncertain = budget.totals()
                        print(f"{phase}: {n}/{len(jobs)} {dict(count)}; recorded cost ${known:.4f}, reserved/uncertain ${uncertain:.4f}", flush=True)
                    submit()
        save(directory / "run_summary.json", {"finished_utc": now(), "counts": dict(count), "budget_totals": budget.totals()})
    finally:
        lockpath.unlink(missing_ok=True)


def ratio(a, b):
    return a / b if b else None


def metrics(y, pred):
    if len(y) != len(pred): raise ValueError("length mismatch")
    tp = sum(a and b for a, b in zip(y, pred)); tn = sum(not a and not b for a, b in zip(y, pred))
    fp = sum(not a and b for a, b in zip(y, pred)); fn = sum(a and not b for a, b in zip(y, pred))
    n = len(y)
    recall, spec = ratio(tp, tp+fn), ratio(tn, tn+fp)
    posf, negf = ratio(2*tp, 2*tp+fp+fn), ratio(2*tn, 2*tn+fp+fn)
    acc = ratio(tp+tn, n)
    pe = ((tp+fn)*(tp+fp)+(tn+fp)*(tn+fn))/n**2 if n else None
    return {"n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": acc, "precision": ratio(tp, tp+fp), "recall": recall, "specificity": spec,
            "balanced_accuracy": (recall+spec)/2 if recall is not None and spec is not None else None,
            "macro_f1": (posf+negf)/2 if posf is not None and negf is not None else None,
            "mcc": ratio(tp*tn-fp*fn, math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),
            "kappa": ratio(acc-pe, 1-pe) if n else None}


def quantile(values, q):
    values = sorted(values)
    p = (len(values)-1)*q
    lo, hi = math.floor(p), math.ceil(p)
    return values[lo] + (values[hi]-values[lo])*(p-lo)


def bootstrap(rows, labels, results, reps, seed):
    groups = defaultdict(list)
    for r in rows: groups[r["source_id"]].append(r["id"])
    keys, rng = sorted(groups), random.Random(seed)
    values = defaultdict(list)
    for _ in range(reps):
        ids = [i for s in rng.choices(keys, k=len(keys)) for i in groups[s]]
        ms = {m: metrics([labels[i]["unsupported"] for i in ids], [results[(i,m)]["prediction"]["unsupported"] for i in ids]) for m in METHODS}
        for metric in ("balanced_accuracy", "macro_f1", "recall", "specificity", "accuracy"):
            a, b = ms["overall"][metric], ms["claim_by_claim"][metric]
            if a is not None and b is not None:
                for name, value in (("overall", a), ("claim_by_claim", b), ("difference_claims_minus_overall", b-a)):
                    values[f"{name}.{metric}"].append(value)
    return {k: {"low": quantile(v,.025), "high": quantile(v,.975), "valid_draws": len(v)} for k,v in values.items()}


def analyze(phase):
    folder = ROOT / "results" / phase
    plan = read_json(folder / "plan.json")
    p = plan["protocol"]
    split = "development" if phase == "pilot" else "test"
    labels = {r["id"]: r for r in read_rows(ROOT / f"data/processed/{split}_labels.jsonl")}
    results = {}
    for f in (folder / "responses").glob("*.json"):
        r = read_json(f)
        if r["protocol_hash"] != plan["protocol_hash"]: raise RuntimeError("Mixed protocol results")
        key = (r["id"], r["approach"])
        if key in results: raise RuntimeError("Duplicate result")
        results[key] = r
    rows = p["inputs"]
    paired = [r for r in rows if all(results.get((r["id"],m),{}).get("status") == "valid" for m in METHODS)]
    summary = {"phase": phase, "protocol_hash": plan["protocol_hash"], "planned_answers": len(rows),
               "planned_judgments": len(rows)*2, "collected_judgments": len(results), "paired_valid_answers": len(paired),
               "source_groups": len(set(r["source_id"] for r in paired)), "methods": {},
               "positive_reference_answers": sum(labels[r["id"]]["unsupported"] for r in rows)}
    summary["early_stop"] = read_json(folder / "early_stop.json") if (folder / "early_stop.json").exists() else None
    for m in METHODS:
        collected = [results[(r["id"],m)] for r in rows if (r["id"],m) in results]
        valid = [r for r in collected if r["status"] == "valid"]
        y = [labels[r["id"]]["unsupported"] for r in paired]
        pred = [results[(r["id"],m)]["prediction"]["unsupported"] for r in paired]
        attempts = [a for r in collected for a in r["attempts"]]
        usage = [a.get("raw_response",{}).get("usage",{}) for a in attempts]
        times = [sum(a["elapsed_seconds"] for a in r["attempts"]) for r in collected]
        summary["methods"][m] = {"metrics_paired_valid": metrics(y,pred), "valid": len(valid),
           "invalid": len(collected)-len(valid), "missing": len(rows)-len(collected),
           "completed_judgments": len(collected),
           "completion_fraction": len(collected)/len(rows),
           "coverage": ratio(len(valid),len(collected)),
           "accuracy_failures_wrong": ratio(sum(r["prediction"]["unsupported"] == labels[r["id"]]["unsupported"] for r in valid),len(collected)),
           "total_prompt_tokens": sum(u.get("prompt_tokens",0) for u in usage),
           "total_completion_tokens": sum(u.get("completion_tokens",0) for u in usage),
           "total_reasoning_tokens": sum(u.get("completion_tokens_details",{}).get("reasoning_tokens",0) for u in usage),
           "reported_cost_usd": sum(u.get("cost",0) or 0 for u in usage),
           "attempts_without_cost": sum(u.get("cost") is None for u in usage),
           "attempts": len(attempts), "median_request_seconds": statistics.median(times) if times else None,
           "total_request_seconds": sum(times), "providers": dict(Counter(a.get("raw_response",{}).get("provider", "unreported") for a in attempts)),
           "returned_models": dict(Counter(a.get("raw_response",{}).get("model", "unreported") for a in attempts))}
        summary["methods"][m]["empty_claim_arrays"] = sum(not x["prediction"].get("claims", [1]) for x in valid) if m == "claim_by_claim" else None
        summary["methods"][m]["failure_reasons"] = dict(Counter(a.get("error", a.get("validation_error", "unknown")) for x in collected if x["status"] != "valid" for a in x["attempts"]))
        paired_calls = [results[(x["id"],m)] for x in paired]
        paired_usage = [a.get("raw_response",{}).get("usage",{}) for x in paired_calls for a in x["attempts"]]
        summary["methods"][m]["paired_operations"] = {
            "mean_completion_tokens": ratio(sum(u.get("completion_tokens",0) for u in paired_usage),len(paired)),
            "mean_prompt_tokens": ratio(sum(u.get("prompt_tokens",0) for u in paired_usage),len(paired)),
            "median_request_seconds": statistics.median(sum(a["elapsed_seconds"] for a in x["attempts"]) for x in paired_calls) if paired_calls else None,
            "reported_cost_usd": sum(u.get("cost",0) or 0 for u in paired_usage),
        }
    if paired:
        y = [labels[r["id"]]["unsupported"] for r in paired]
        summary["always_supported_baseline"] = metrics(y,[False]*len(y))
        summary["bootstrap_95_ci"] = bootstrap(paired, labels, results, p["config"]["bootstrap_replicates"], p["config"]["seed"])
        summary["subgroups"] = {}
        for field, cut in (("evidence",p["subgroups"]["evidence_character_threshold"]),("answer",p["subgroups"]["answer_character_threshold"])):
            for size in ("short", "long"):
                sub = [r for r in paired if (len(r[field]) <= cut) == (size == "short")]
                summary["subgroups"][f"{field}_{size}"] = {m: metrics([labels[r["id"]]["unsupported"] for r in sub], [results[(r["id"],m)]["prediction"]["unsupported"] for r in sub]) for m in METHODS}
        summary["exclude_implicit_true_span_sensitivity"] = {m: metrics([any(not s.get("implicit_true",False) for s in labels[r["id"]]["spans"]) for r in paired], [results[(r["id"],m)]["prediction"]["unsupported"] for r in paired]) for m in METHODS}
    errors = []
    for r in paired:
        predictions = {m: results[(r["id"],m)]["prediction"] for m in METHODS}
        if any(v["unsupported"] != labels[r["id"]]["unsupported"] for v in predictions.values()):
            errors.append({**r,"reference":labels[r["id"]],"judgments":predictions})
    save(folder / "metrics.json", summary)
    save(folder / "error_cases.json", errors)
    print(json.dumps({k: summary[k] for k in ("phase","collected_judgments","paired_valid_answers","source_groups","methods")},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check-key", "freeze", "run", "analyze"))
    parser.add_argument("--phase", choices=("pilot", "test"), default="pilot")
    args = parser.parse_args()
    {"check-key": check_key, "freeze": lambda: prepare_plan(args.phase), "run": lambda: run(args.phase), "analyze": lambda: analyze(args.phase)}[args.command]()

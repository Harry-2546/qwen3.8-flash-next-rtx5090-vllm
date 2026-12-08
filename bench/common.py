"""Shared helpers for quick.py / normal.py (speed tests against the vLLM server on :8036)."""
import json, os, re, subprocess, threading, time, urllib.request, statistics as st

B = os.environ.get("BENCH_URL", "http://localhost:8036")
M = os.environ.get("BENCH_MODEL", "vllm/qwen3.8-flash-next")
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results.jsonl")
BASALT = os.path.join(os.path.expanduser(os.environ.get("BASALT_FIXTURES", "~/basalt/data/bench")), "")
RETRIES = 2  # re-run an item this many times if foreign (production) requests overlapped it


def _req(path, body):
    return urllib.request.Request(B + path, json.dumps(body).encode(), {"Content-Type": "application/json"})


def post(path, body, timeout=900):
    return json.load(urllib.request.urlopen(_req(path, body), timeout=timeout))


def stream(path, body, timeout=900):
    """Streamed request. Returns (completion_tokens, t_first_token, t_end) relative to send time."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    t0 = time.time(); tf = None; n = 0
    for line in urllib.request.urlopen(_req(path, body), timeout=timeout):
        if not line.startswith(b"data:") or b"[DONE]" in line:
            continue
        d = json.loads(line[5:])
        if tf is None and d.get("choices"):
            tf = time.time() - t0
        if d.get("usage"):
            n = d["usage"]["completion_tokens"]
    return n, tf, time.time() - t0


def metrics():
    t = urllib.request.urlopen(B + "/metrics", timeout=30).read().decode()
    g = lambda n: sum(float(m) for m in re.findall(r"^vllm:%s(?:\{[^}]*\})? ([0-9.e+]+)$" % n, t, re.M))
    return {"acc": g("spec_decode_num_accepted_tokens_total"), "drafts": g("spec_decode_num_drafts_total"),
            "dtok": g("spec_decode_num_draft_tokens_total"), "done": g("request_success_total"),
            "running": g("num_requests_running"), "waiting": g("num_requests_waiting")}


def ids(name):
    return [int(x) for x in open(BASALT + name).read().strip().split(",")]


class Clocks:
    """Samples per-GPU graphics clock every 250 ms while an item runs."""
    def __init__(self):
        self.tag = None; self.s = []; self.stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=index,clocks.gr,utilization.gpu", "--format=csv,noheader,nounits",
                              "-lms", "250"], stdout=subprocess.PIPE, text=True)
        for line in p.stdout:
            if self.stop:
                p.kill(); break
            f = [x.strip() for x in line.split(",")]
            if self.tag and float(f[2]) >= 50:
                self.s.append((self.tag, int(f[0]), float(f[1])))

    def summary(self, tag):
        return [round(st.median([c for t, g, c in self.s if t == tag and g == i] or [0])) for i in range(4)]


def run_item(name, fn, ours, clocks, res):
    """Run fn() (returns a dict of numbers); ours = number of requests fn sends.
    Retries when other clients' requests overlapped the item."""
    for attempt in range(RETRIES + 1):
        m0 = metrics()
        clocks.tag = name + str(attempt)
        r = fn()
        clocks.tag = None
        m1 = metrics()
        foreign = int(round(m1["done"] - m0["done"] - ours)) + int(m0["running"] + m0["waiting"])
        if m1["drafts"] > m0["drafts"]:
            r["accept_len"] = round(1 + (m1["acc"] - m0["acc"]) / (m1["drafts"] - m0["drafts"]), 2)
            r["accept_pct"] = round(100 * (m1["acc"] - m0["acc"]) / (m1["dtok"] - m0["dtok"]), 1)
        r["clk"] = clocks.summary(name + str(attempt))
        if foreign <= 0:
            break
        r["foreign"] = foreign
        print(f"  {name}: {foreign} foreign request(s) overlapped, retry {attempt + 1}/{RETRIES}", flush=True)
        time.sleep(5)
    res[name] = r
    print(f"  {name}: {json.dumps(r)}", flush=True)
    return r


def header(kind, label):
    def sh(cmd):
        try:
            return subprocess.check_output(cmd, shell=True, text=True).strip()
        except Exception:
            return ""
    return {"kind": kind, "label": label, "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "container": sh("docker ps --filter publish=8036 --format '{{.Names}}'"),
            "free_mib": [int(x) for x in sh("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits").split()]}


def save(res):
    with open(RESULTS, "a") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(f"saved -> {RESULTS}")

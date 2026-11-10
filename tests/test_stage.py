"""Step 10 check: run every beat in order and make sure no time, call count or token count
is printed. Calls the model (about $0.06).

    uv run python tests/test_stage.py
"""
import re
import subprocess
import sys

BEATS = [["prep"], ["restart"], ["chat2"], ["swap"], ["unknown"], ["bob"], ["open"], ["count"],
         ["delete", "4"], ["promote"], ["evals"], ["evals", "--break"], ["behavior"]]
out = ""
for b in BEATS:
    r = subprocess.run([sys.executable, "stage.py", *b], capture_output=True, text=True)
    assert r.returncode == 0, (b, r.stderr[-500:])
    out += r.stdout
subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0,'steps'); from store import reset_customer; reset_customer(4)"], check=True)
bad = re.findall(r"\b(\d+(\.\d+)?\s?ms|latency|tokens?|calls?)\b", out, re.I)
assert not bad, bad
assert out.count("PASS  ") >= 8 and "(no rows)" in out and "FAIL  No duplicate current edges" in out and "PASS  No duplicate current edges" in out
assert "rejected" in out and "does not say 'friend'" in out, "the promote beat must reject the bad family call"
assert "PASS  No candidate stuck or failed" in out and "ALARM" not in out
print("OK: every beat ran; no times, call counts or token counts in the output")

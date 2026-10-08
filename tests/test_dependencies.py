import sys
import subprocess
import pytest

def test_tracegc_imports_no_third_party_dependencies():
    """Importing tracegc must not pull in any third-party dependencies."""
    # Run in a clean subprocess to observe only the modules imported by `import tracegc`
    code = """
import sys
initial_modules = set(sys.modules.keys())
import tracegc
new_modules = set(sys.modules.keys()) - initial_modules

# Standard library modules and tracegc internal modules are permitted
# Any third party package (e.g. requests, pydantic, langchain, etc.) is forbidden
# Specifically check stdlib sys.stdlib_module_names if available (Python 3.10+)
stdlib_names = getattr(sys, "stdlib_module_names", set())

third_party = []
for mod in new_modules:
    top_pkg = mod.split(".")[0]
    if top_pkg.startswith("_"):
        continue
    if top_pkg in {"tracegc"}:
        continue
    if stdlib_names and top_pkg in stdlib_names:
        continue
    # For older pythons or builtins/stdlib not in stdlib_module_names
    # Verify module has no __file__ or __file__ is in python stdlib directory
    m = sys.modules.get(mod)
    f = getattr(m, "__file__", "")
    if f and ("site-packages" in f or "dist-packages" in f):
        third_party.append((mod, f))

if third_party:
    print(f"FORBIDDEN_THIRD_PARTY: {third_party}")
    sys.exit(1)
print("OK")
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"Importing tracegc pulled in third-party modules: {res.stdout}\n{res.stderr}"


def test_readme_quick_start_without_tracegc_storage():
    """README Quick Start verbatim must work when tracegc_storage is not installed."""
    code = """
import sys
# Block tracegc_storage to simulate environment with only core installed
sys.modules["tracegc_storage"] = None

from tracegc import TraceGC

client = TraceGC()

# 1. Record structured events as they occur
client.add_event({
    "id": "e001",
    "type": "decision",
    "timestamp": 1000,
    "parent_id": None,
    "content": "Start configuration"
})
client.add_event({
    "id": "e002",
    "type": "set_var",
    "timestamp": 1010,
    "parent_id": "e001",
    "key": "x",
    "value": 10
})
client.add_event({
    "id": "e003",
    "type": "set_var",
    "timestamp": 1020,
    "parent_id": "e002",
    "key": "x",
    "value": 20  # Supersedes x=10
})

# 2. Compact context history deterministically
result = client.compact()
print(result["prompt"])

# 3. Recover full original payload for any pruned event
receipt = client.get_receipt("e002")
assert receipt["value"] == 10 and receipt["pruned"] is True
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"Quick start failed: {res.stdout}\n{res.stderr}"
    expected_prompt = "Start configuration\n[RECEIPT e002]\nx = 20"
    assert res.stdout.strip() == expected_prompt

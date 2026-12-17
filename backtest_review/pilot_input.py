"""Pass a completed pilot to a follow-up without copying its trades into the bundle."""
import json
import re
from zipfile import ZIP_DEFLATED, ZipFile

from arbbench.protocol import ROOT, record, sha
from backtest_review import train_budget, train_gate


def require(test, detail):
    if not test:
        raise ArithmeticError(detail)


def pack(path, source, module, **plan):
    if not re.fullmatch("budget_[0-9a-f]{12}", source):
        raise ValueError("Invalid pilot ID")
    record(module+"_register","panel",train_budget.DAYS,source=source,**plan)
    src = ROOT/"outputs"/source/"summary.json"
    data = json.loads(src.read_text())
    require(data["complete"] and data["run_id"] == source, "Incomplete pilot")
    train_budget.pack(path,data["receipt"]["source"])
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        for name in ("pilot_input",module):
            file = f"backtest_review/{name}.py"
            z.write(ROOT/file,file)
        z.writestr("pilot.json",json.dumps(dict(source=source,digest=sha(src))))


def verified(workspace):
    meta = json.loads((ROOT/"pilot.json").read_text())
    source = workspace/"outputs"/meta["source"]/"summary.json"
    require(sha(source)==meta["digest"], "Pilot changed")
    data = json.loads(source.read_text())
    require(data["run_id"] == meta["source"] and data["complete"] and
            set(data["days"]) == set(train_budget.DAYS), "Wrong pilot")
    require(data["receipt"] == json.loads((ROOT/"receipt.json").read_text()), "Gate drift")
    receipt = workspace/"outputs"/data["receipt"]["source"]/"summary.json"
    require(sha(receipt) == data["receipt"]["digest"], "Different admission receipt")
    gate = train_budget.admission(receipt,data["receipt"]["source"])
    return meta,data,gate

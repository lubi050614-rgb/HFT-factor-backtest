"""Check versioned factor IDs and history read-only. Never evaluate historical scores."""
import ast
from collections import Counter
import csv
import hashlib
import json
import re

from arbbench.protocol import ROOT, RESULT, DAYS, record
from backtest_review.attribution import csv_file

# 819462b, normalized LF for cross-platform checkouts. Preserve the byte hashes as well.
FROZEN = {
    "factor_registry.csv":"0b25f6152af3711921c8bcdd520f85549fea28ae2ac0f5c738097c19f7f594ba",
    "predictive_scores.csv":"55bee32badcd5bce1f04414a10dbbc0a827a4f39ad640c157519e19a54181f91",
    "taker_scores.csv":"04b604ab648798421a9f1a18811967a60ae25f4b093272ff39801f19333a8e05",
    "maker_scores.csv":"927945e0c6306f7efa5551b551d12fee3356ec91262bff8f4c18ae400cda0c60",
    "registry_sources.json":"efc627eac76ed9c362fbdfb379b1aefd744ce1d72a33ff01ecc109723addd643",
}
RESTORED = {"wdi_mom_90s", "rv_asym_300s", "dd_flow_300s"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def version(data, expected):
    lf = data.replace(b"\r\n", b"\n")
    choices = {"raw":data, "LF":lf, "CRLF":lf.replace(b"\n", b"\r\n")}
    if lf.endswith(b"\n"):
        choices["final_CRLF"] = lf[:-1]+b"\r\n"
    for pattern, value in choices.items():
        if digest(value) == expected:
            return pattern
    raise ValueError(f"Unknown byte change for version {expected}")


def checked(name, expected):
    path = ROOT/name.replace("\\", "/")
    if not path.resolve(strict=True).is_relative_to(ROOT):
        raise ValueError("Outside repository")
    data = path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(), raw_sha256=digest(data),
                expected=expected, match=version(data, expected))


def index(name):
    with (RESULT/name).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {r["factor_id"]:r for r in rows}
    if len(rows) != 479 or len(result) != len(rows):
        raise ValueError(f"Missing or duplicate ID in {name}")
    return result


class InputTrace:
    """Walk Polars expressions without materializing a single row of market data."""
    def __init__(self, columns=None):
        self.columns = columns

    def select(self, *expressions):
        columns = {}
        for expr in expressions:
            names = set(expr.meta.root_names())
            columns[expr.meta.output_name()] = (names if self.columns is None else
                set().union(*(self.columns[n] for n in names)))
        return InputTrace(columns)

    def __getitem__(self, name):
        return self.columns[name]


def dependencies(row, code):
    # Deliberately fail on a new dynamic column lookup instead of guessing its inputs.
    calls = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call)]
    cols, aliases = set(), set()
    for call in calls:
        attr = getattr(call.func, "attr", "")
        if attr == "col":
            if len(call.args) != 1 or not isinstance(call.args[0], ast.Constant):
                raise ValueError("Dynamic column requires manual review")
            cols.add(call.args[0].value)
        elif attr == "alias" and call.args and isinstance(call.args[0], ast.Constant):
            aliases.add(call.args[0].value)
    inputs = cols - aliases
    if row["origin"] == "reconstructed":
        from microbench.factors import reconstructed
        inputs = set(reconstructed()[row["name"]].meta.root_names())
    else:
        from hft_autofactor.explore.registry import load_prototype_spec
        spec = load_prototype_spec(ROOT/row["source"])
        if spec.name != row["name"] or spec.compute(InputTrace()) != inputs:
            raise ValueError(f"Expression trace drift {row['name']}")
    declared = re.sub(r"\s*\([^()]*\)", "", row["declared_inputs"])
    if set(v.strip() for v in declared.split(",")) != inputs or any(x.startswith("fwd_") for x in inputs):
        raise ValueError(f"Dependency drift {row['name']}")
    return ",".join(sorted(inputs))


def audit():
    record("factor_audit", "legacy", DAYS, kind="historical_score_import")
    sources = [checked(str((RESULT/name).relative_to(ROOT)), expected)
               for name, expected in FROZEN.items()]
    prior = json.loads((RESULT/"registry_sources.json").read_text(encoding="utf8"))
    sources.extend(checked(name, expected) for name, expected in prior.items())
    registry = index("factor_registry.csv")
    scores = [index(name) for name in FROZEN if name.endswith("_scores.csv")]
    rows = []
    for fid, row in registry.items():
        if (fid != digest(("etf:"+row["name"]).encode())[:24] or
                (row["origin"] == "reconstructed") != (row["name"] in RESTORED) or
                (row["origin"] == "v3") != (row["reference"] == "true")):
            raise ValueError(f"Invalid registry record {fid}")
        joined = dict(row)
        for table in scores:
            score = table[fid]
            if score["status"] != "historical_only":
                raise ValueError("Expected frozen history")
            for key, value in score.items():
                if joined.setdefault(key, value) != value:
                    raise ValueError(f"Score conflict {fid} {key}")
        provenance = checked(row["source"], row["version"])
        code = (ROOT/row["source"]).read_bytes()
        joined.update(raw_sha256=provenance["raw_sha256"], hash_match=provenance["match"],
                      dependencies=dependencies(row, code))
        rows.append(joined)
    if Counter(r["origin"] for r in rows) != {"library":466, "v3":10, "reconstructed":3}:
        raise ValueError("Unexpected universe")
    dest = ROOT/"outputs/factor-audit"
    dest.mkdir(parents=True, exist_ok=True)
    csv_file(dest/"sources.csv", sources)
    csv_file(dest/"pool.csv", rows)
    print(len(rows), "IDs", len(scores), "score tables", Counter(r["hash_match"] for r in rows))


if __name__ == "__main__":
    audit()

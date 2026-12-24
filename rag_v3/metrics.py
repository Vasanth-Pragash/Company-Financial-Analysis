"""Data-driven metric semantics and conservative ranking policy.

Reported values do not need a registry entry. An unknown metric inherits its
printed unit, but never inherits a guessed ranking direction or definition.
Edit metric_definitions.json to register organization-specific conventions.
"""
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


@dataclass(frozen=True)
class MetricRule:
    aliases: tuple = ()
    unit_kind: str = "any"
    direction: str = "none"
    period_kind: str = "unknown"
    sector: str = "any"
    allow_amount: bool = False
    formula: tuple | None = None


def ratio_formula(value):
    if value is None: return None
    if not isinstance(value,dict) or set(value)!={"numerator","denominator"} or not all(isinstance(v,str) and normalize(v) for v in value.values()):
        raise ValueError("A custom ratio formula must name a numerator and denominator.")
    return (value["numerator"],value["denominator"])


def load_rules(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    result, alias_map = {}, {}
    for name, fields in raw.items():
        key = normalize(name)
        rule = MetricRule(**{**fields,"aliases":tuple(normalize(a) for a in fields.get("aliases",[])),"formula":ratio_formula(fields.get("formula"))})
        if not key or rule.direction not in {"higher","lower","none"} or rule.unit_kind not in {"any","percent","ratio","multiple","currency","days","count"} or rule.period_kind not in {"snapshot","duration","unknown"}:
            raise ValueError(f"Invalid metric definition: {name}")
        result[key] = rule
        for alias in (key,*rule.aliases):
            if alias in alias_map and alias_map[alias]!=key:
                raise ValueError(f"Ambiguous metric alias: {alias}")
            alias_map[alias] = key
    return result,alias_map


RULES, ALIAS_MAP = load_rules(Path(__file__).with_name("metric_definitions.json"))
ALIASES = {name:rule.aliases for name,rule in RULES.items()}


def metric_name(label):
    # Only strip an explicit unit suffix, never meaningful label text such as
    # inventory days, net debt, or adjusted/unadjusted unknown metrics.
    label = re.sub(r"\s*\((?:x|times|days|%|bps|percent|count)\)\s*$", "", str(label), flags=re.I)
    name = normalize(label)
    name = re.sub(r" (?:in )?(?:(?:rs|inr|usd) )?(?:crores?|cr|lakhs?|mn|millions?|thousands?|percent|rs|inr|usd|bps)$", "", name)
    base = re.sub(r"^(?:adjusted|unadjusted|normalized|normalised|restated|standalone|consolidated) ","",name)
    if base in ALIAS_MAP:
        name = base
    # A model may give both a metric's expansion and its acronym in the same
    # label. Strip only a redundant acronym (not meaningful qualifiers).
    words = name.split()
    if len(words) > 2:
        expanded = ALIAS_MAP.get(" ".join(words[:-1]))
        if expanded and ALIAS_MAP.get(words[-1]) == expanded:
            return expanded
        if words[-1] == "".join(word[0] for word in words[:-1]):
            name = " ".join(words[:-1])
    return ALIAS_MAP.get(name,name)


def matching_metric(label, names):
    """Match a model output to a unique metric in this request, not a new registry."""
    name = metric_name(label)
    names = list(dict.fromkeys(metric_name(item) for item in names))
    if name in names:
        return name

    def expanded_and_short(expanded, short):
        words = expanded.split()
        if len(words) > 2 and words[-1] == short:
            words = words[:-1]
        return len(words) >= 2 and short == "".join(word[0] for word in words)

    matches = [item for item in names if expanded_and_short(item, name)
               or expanded_and_short(name, item)]
    return matches[0] if len(matches) == 1 else None


def direction_override(metric, question):
    """Honor explicit ordering. A single global sort is intentional; for
    metric-specific directions require an adjacent named metric.
    """
    q = normalize(question)
    named = sorted({metric,*ALIASES.get(metric,())},key=len,reverse=True)
    for name in named:
        for direction,word in (("higher","higher"),("lower","lower")):
            if (re.search(rf"\b{re.escape(name)} {word} (?:is )?better\b",q)
                    or re.search(rf"\b{word} (?:is )?better for {re.escape(name)}\b",q)):
                return direction
            extreme = "highest" if direction=="higher" else "lowest"
            if re.search(rf"\b{extreme} {re.escape(name)}\b",q):
                return direction
    if re.search(r"\b(?:highest to lowest|largest to smallest|descending|highest first)\b",q):
        return "higher"
    if re.search(r"\b(?:lowest to highest|smallest to largest|ascending|lowest first)\b",q):
        return "lower"
    return None


def metric_rule(metric, question="", overrides=None):
    name = metric_name(metric)
    rule = RULES.get(name,MetricRule())
    if overrides and name in overrides:
        fields = overrides[name]
        if isinstance(fields,str):
            fields = {"direction":fields}
        if not isinstance(fields,dict) or set(fields)-{"direction","unit_kind","period_kind","formula"}:
            raise ValueError(f"Invalid metric override for {name}.")
        fields = dict(fields)
        if "formula" in fields: fields["formula"] = ratio_formula(fields["formula"])
        rule = replace(rule,**fields)
        if rule.direction not in {"higher","lower","none"} or rule.unit_kind not in {"any","percent","ratio","multiple","days","currency","count"} or rule.period_kind not in {"duration","snapshot","unknown"}:
            raise ValueError(f"Invalid metric override for {name}.")
    explicit = direction_override(name,question)
    if explicit:
        rule = replace(rule,direction=explicit)
    if rule.allow_amount and re.search(r"\b(?:npa|gnpa|nnpa)\s+(?:amount|balance|quantum)\b",question,re.I):
        rule = replace(rule,unit_kind="currency",direction="none")
    return rule


def defined_ratio(question):
    """A deliberate, unambiguous chat syntax; no model-generated formula/eval.
    Example: Rank "operating efficiency" defined as "operating profit" divided by "revenue".
    """
    match = re.search(r'"([^"\n]{1,120})"\s+(?:defined\s+as|=|as)\s+"([^"\n]{1,120})"\s+(?:divided\s+by|/)\s+"([^"\n]{1,120})"',question,re.I)
    if not match:
        return question,{}
    name, numerator, denominator = map(metric_name,match.groups())
    if not all((name,numerator,denominator)) or name in {numerator,denominator}:
        raise ValueError("Choose a distinct name for the custom ratio.")
    return (question[:match.start()]+f'"{name}"'+question[match.end():],
            {name:{"formula":{"numerator":numerator,"denominator":denominator},"unit_kind":"percent","period_kind":"duration"}})


def unit_kind(unit):
    unit = str(unit or "")
    if unit in {"%","bps"}: return "percent"
    if unit in {"multiple","x","times"}: return "multiple"
    if unit in {"days","count"}: return unit
    if unit.split(" ")[0] in {"INR","USD","EUR","GBP","$"}: return "currency"
    return "unknown"


def compatible_unit(rule, unit):
    observed = unit_kind(unit)
    return (observed!="unknown" or str(unit) not in {"","unknown"}) if rule.unit_kind=="any" else (
        observed in {"percent","multiple"} if rule.unit_kind=="ratio" else observed==rule.unit_kind)


def comparable_unit(rule, unit):
    """Base amounts are normalized; percentage and bps share a dimension.
    A configured dimensionless ratio may use a multiple or a percentage.
    Currency, per-share and unlabelled scale units never get mixed.
    """
    if unit_kind(unit) in {"percent","multiple"}:
        return "multiple" if rule.unit_kind=="ratio" else "%" if unit_kind(unit)=="percent" else "multiple"
    if "per share" in unit:
        return unit
    return unit.split()[0] if unit else ""


@lru_cache(maxsize=24)
def _indexed_labels(db, stamp, companies):
    """Discover arbitrary source labels from existing native facts, no reindex."""
    with closing(sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro",uri=True)) as con:
        where = " WHERE f.company IN ("+",".join("?" for _ in companies)+")" if companies else ""
        sql = "SELECT DISTINCT json_extract(j.value,'$.label') FROM pages p JOIN active_files f ON p.file_id=f.id JOIN json_each(p.facts) j"+where
        return tuple(metric_name(label) for (label,) in con.execute(sql,companies) if isinstance(label,str))


def discover_metrics(question, db, companies=()):
    """Only exact multi-word source labels; never model-invented aliases.
    Quoted labels and explicit metrics= remain supported for single words.
    """
    path = Path(db)
    if not path.is_file(): return []
    wal = Path(str(path)+"-wal")
    stamps = (path.stat().st_mtime_ns,path.stat().st_size,wal.stat().st_mtime_ns if wal.exists() else 0)
    q = " "+normalize(question)+" "
    try:
        labels = _indexed_labels(str(path.resolve()),stamps,tuple(sorted(companies)))
    except sqlite3.Error:
        return []
    return sorted({label for label in labels if label not in RULES and 2<=len(label.split())<=12
                   and len(label)>=7 and " "+label+" " in q},key=lambda label:(-len(label),label))

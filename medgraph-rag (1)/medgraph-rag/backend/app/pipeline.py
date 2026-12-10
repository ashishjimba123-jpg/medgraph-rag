"""MedGraph-RAG pipeline.

question -> plan (Cypher) -> schema-validate + self-correct -> execute on patient graph
         -> answer composed ONLY from returned graph rows, each sentence citing its evidence path.
Also: claim verifier for LLM-written summaries, a naive vector-RAG baseline, and a small benchmark.
"""
import difflib
import math
import re
from collections import Counter

from . import cypher as cy
from .graph import build_graph

G = build_graph()

# =========================================================================== entities
BRAND = {"advil": "Ibuprofen", "motrin": "Ibuprofen", "aleve": "Naproxen", "coumadin": "Warfarin",
         "glucophage": "Metformin", "lipitor": "Atorvastatin", "plavix": "Clopidogrel", "zoloft": "Sertraline",
         "ventolin": "Albuterol", "lasix": "Furosemide", "zestril": "Lisinopril", "ultram": "Tramadol",
         "amoxil": "Amoxicillin", "prilosec": "Omeprazole", "lantus": "Insulin Glargine"}
COND_KW = {"Type 2 Diabetes": ["type 2 diabetes", "diabetes", "t2dm"],
           "Hypertension": ["hypertension", "high blood pressure", "htn"],
           "Chronic Kidney Disease Stage 4": ["chronic kidney disease", "kidney disease", "ckd"],
           "Asthma": ["asthma"], "Atrial Fibrillation": ["atrial fibrillation", "afib", "a-fib"],
           "Heart Failure": ["heart failure", "chf"], "Peptic Ulcer Disease": ["peptic ulcer", "ulcer"],
           "Depression": ["depression"], "Hyperlipidemia": ["hyperlipidemia", "high cholesterol"],
           "Myocardial Infarction": ["myocardial infarction", "heart attack"]}
LAB_KW = {"eGFR": ["egfr"], "HbA1c": ["hba1c", "a1c"], "Potassium": ["potassium"], "INR": ["inr"],
          "LDL": ["ldl"], "Hemoglobin": ["hemoglobin"]}


def _names(label):
    return [G.nodes[i]["props"]["name"] for i in G.by_label[label]]


for _n in _names("Condition"):
    COND_KW.setdefault(_n, [_n.lower()])
for _n in _names("Lab"):
    LAB_KW.setdefault(_n, [_n.lower()])


def find_entities(text):
    t = text.lower()

    def has(kw):
        return re.search(r"(?<![a-z0-9])" + re.escape(kw.lower()) + r"s?(?![a-z0-9])", t)

    drugs = [d for d in _names("Drug") if has(d)]
    drugs += [c for b, c in BRAND.items() if has(b) and c not in drugs]
    return {"drugs": drugs, "classes": [c for c in _names("DrugClass") if has(c)],
            "conds": [c for c, k in COND_KW.items() if any(has(x) for x in k)],
            "labs": [l for l, k in LAB_KW.items() if any(has(x) for x in k)]}


# =========================================================================== Cypher templates
def _p(pid):
    return f"(p:Patient {{id:'{pid}'}})"


def _s(x):
    return x.replace("\\", "\\\\").replace("'", "\\'")


def q_current(pid):
    return (f"MATCH {_p(pid)}-[t:TAKES]->(d:Drug) WHERE t.end IS NULL "
            "RETURN d.name AS drug, t.dose AS dose, t.frequency AS frequency, t.start AS since ORDER BY t.start")


def q_history(pid, date=None):
    cond = f"t.start <= '{date}' AND (t.end IS NULL OR t.end >= '{date}')" if date else "t.end IS NOT NULL"
    return (f"MATCH {_p(pid)}-[t:TAKES]->(d:Drug) WHERE {cond} "
            "RETURN d.name AS drug, t.dose AS dose, t.start AS since, t.end AS until, t.reason_stopped AS reason "
            "ORDER BY t.start")


def q_drug(pid, drug):
    return (f"MATCH {_p(pid)}-[t:TAKES]->(d:Drug {{name:'{_s(drug)}'}}) "
            "RETURN d.name AS drug, t.dose AS dose, t.frequency AS frequency, t.start AS since, "
            "t.end AS until, t.reason_stopped AS reason")


def q_allergies(pid):
    return (f"MATCH {_p(pid)}-[a:ALLERGIC_TO]->(x) "
            "RETURN x.name AS allergen, a.reaction AS reaction, a.severity AS severity")


def q_allergy_name(pid, name):
    return (f"MATCH {_p(pid)}-[a:ALLERGIC_TO]->(x) WHERE x.name = '{_s(name)}' "
            "RETURN x.name AS allergen, a.reaction AS reaction, a.severity AS severity")


def q_conditions(pid):
    return (f"MATCH {_p(pid)}-[h:HAS_CONDITION]->(c:Condition) "
            "RETURN c.name AS condition, h.status AS status, h.since AS since ORDER BY h.since")


def q_has(pid, c):
    return (f"MATCH {_p(pid)}-[h:HAS_CONDITION]->(c:Condition {{name:'{_s(c)}'}}) "
            "RETURN c.name AS condition, h.status AS status, h.since AS since")


def q_ruled(pid, c):
    return (f"MATCH {_p(pid)}-[r:RULED_OUT]->(c:Condition {{name:'{_s(c)}'}}) "
            "RETURN c.name AS condition, r.date AS date")


def q_labs(pid, lab=None, latest=False):
    f = f" {{name:'{lab}'}}" if lab else ""
    return (f"MATCH {_p(pid)}-[:HAS_LAB]->(l:Lab{f}) RETURN l.name AS test, l.value AS value, l.unit AS unit, "
            f"l.date AS date ORDER BY l.date DESC" + (" LIMIT 1" if latest else ""))


def q_allergy_direct(pid, drug):  # allergy to the drug itself or to its class
    return (f"MATCH {_p(pid)}-[a:ALLERGIC_TO]->(x), (d:Drug {{name:'{_s(drug)}'}})-[:IN_CLASS]->(c:DrugClass) "
            "WHERE x.name = d.name OR x.name = c.name "
            "RETURN x.name AS allergen, c.name AS drug_class, a.reaction AS reaction, a.severity AS severity")


def q_allergy_cross(pid, drug):  # multi-hop: allergic to a different drug of the same class
    return (f"MATCH {_p(pid)}-[a:ALLERGIC_TO]->(ad:Drug)-[:IN_CLASS]->(c:DrugClass)<-[:IN_CLASS]-"
            f"(d:Drug {{name:'{_s(drug)}'}}) WHERE ad.name <> d.name "
            "RETURN ad.name AS allergen, c.name AS shared_class, a.reaction AS reaction, a.severity AS severity")


def q_contra(pid, drug):  # temporal: only ACTIVE conditions count
    return (f"MATCH {_p(pid)}-[h:HAS_CONDITION]->(c:Condition)<-[ci:CONTRAINDICATED_IN]-(d:Drug {{name:'{_s(drug)}'}}) "
            "WHERE h.status = 'active' RETURN c.name AS condition, ci.severity AS severity, ci.reason AS reason")


def q_inter(pid, drug):  # temporal: only CURRENT medications (no end date)
    return (f"MATCH {_p(pid)}-[t:TAKES]->(cur:Drug)-[i:INTERACTS_WITH]-(d:Drug {{name:'{_s(drug)}'}}) "
            "WHERE t.end IS NULL RETURN cur.name AS current_drug, i.severity AS severity, i.effect AS effect")


# =========================================================================== self-correcting execution
SYN = {"unknown_label": {"medication": "Drug", "medicine": "Drug", "disease": "Condition", "diagnosis": "Condition",
                         "person": "Patient", "labresult": "Lab", "test": "Lab"},
       "unknown_rel": {"PRESCRIBED": "TAKES", "TAKING": "TAKES", "HAS_ALLERGY": "ALLERGIC_TO",
                       "ALLERGY_TO": "ALLERGIC_TO", "DIAGNOSED_WITH": "HAS_CONDITION", "HAS_DISEASE": "HAS_CONDITION",
                       "INTERACTS": "INTERACTS_WITH", "HAS_TEST_RESULT": "HAS_LAB"},
       "unknown_prop": {"drug_name": "name", "medication": "name", "drugname": "name", "dosage": "dose",
                        "end_date": "end", "stop_date": "end", "start_date": "start", "patient_id": "id"}}


def _suggest(kind, bad, valid):
    syn = {k.lower(): v for k, v in SYN.get(kind, {}).items()}
    if syn.get(bad.lower()) in valid:
        return syn[bad.lower()]
    low = {v.lower(): v for v in valid}
    m = difflib.get_close_matches(bad.lower(), list(low), n=1, cutoff=0.6)
    return low[m[0]] if m else None


def repair(q, err):
    """Deterministic repair of a schema error. Returns (new_query, explanation) or None."""
    b = re.escape(err.bad or "")
    if err.kind in ("unknown_label", "unknown_rel", "unknown_prop", "unbound_var"):
        good = _suggest(err.kind, err.bad, err.extra.get("valid", []))
        if not good:
            return None
        pat = {"unknown_label": rf"(?<=:){b}\b", "unknown_rel": rf"(?<=[:|]){b}\b",
               "unknown_prop": rf"(?<=\.){b}\b|(?<=\{{){b}(?=\s*:)|(?<=\{{ ){b}(?=\s*:)|(?<=,){b}(?=\s*:)|(?<=, ){b}(?=\s*:)",
               "unbound_var": rf"\b{b}(?=\.)"}[err.kind]
        new = re.sub(pat, good, q)
        what = err.kind.split("_", 1)[1].replace("rel", "relationship type")
        return (new, f"Replaced {what} '{err.bad}' with '{good}'") if new != q else None
    if err.kind == "bad_direction":
        t = re.escape(err.bad)
        new = re.sub(rf"-\[([^\]]*\b{t}\b[^\]]*)\]->", r"<-[\1]-", q, count=1)
        if new == q:
            new = re.sub(rf"<-\[([^\]]*\b{t}\b[^\]]*)\]-", r"-[\1]->", q, count=1)
        return (new, f"Flipped direction of {err.bad}") if new != q else None
    return None


def run_cypher(query, max_attempts=5):
    """parse -> validate -> execute; on failure repair and retry. Returns (result|None, final_query, trace)."""
    trace, q = [], query
    for attempt in range(1, max_attempts + 1):
        q, notes = cy.normalize(q)
        trace += [{"attempt": attempt, "type": "normalize", "detail": n, "query": q} for n in notes]
        try:
            parsed = cy.parse(q)
            cy.validate(G, parsed)
            res = cy.execute(G, parsed)
            trace.append({"attempt": attempt, "type": "ok", "detail": f"Executed: {len(res['rows'])} row(s)", "query": q})
            return res, q, trace
        except cy.CypherError as e:
            trace.append({"attempt": attempt, "type": "error", "kind": e.kind, "detail": str(e), "query": q})
            fix = repair(q, e) if e.kind not in ("syntax", "unsupported") else None
            if not fix:
                return None, q, trace
            q = fix[0]
            trace.append({"attempt": attempt, "type": "repair", "detail": fix[1], "query": q})
    return None, q, trace


FAULTS = [(r":Drug\b", ":Medication"), (r":Condition\b", ":Disease"), (r":TAKES\b", ":PRESCRIBED"),
          (r"\bd\.name\b", "d.drug_name"), (r":ALLERGIC_TO\b", ":HAS_ALLERGY"), (r":Lab\b", ":LabResult")]


def inject_fault(q):
    """Demo helper: corrupt a draft query the way a weak LLM would, to show the repair loop."""
    n = 0
    for pat, rep in FAULTS:
        if n < 2 and re.search(pat, q):
            q, n = re.sub(pat, rep, q, count=1), n + 1
    return q


# =========================================================================== planning
def plan(pid, question):
    low = question.lower()
    E = find_entities(question)
    drugs, conds, labs = E["drugs"], E["conds"], E["labs"]
    date = re.search(r"\b\d{4}-\d{2}-\d{2}\b", low)
    W = lambda p: re.search(p, low)
    if drugs and W(r"\b(safe|safely|okay|ok|can (he|she|they|we|i|you)|could|should|start|prescribe|give|"
                   r"contraindicat\w*|interact\w*|conflict\w*|risk|allowed|avoid)\b"):
        steps = []
        for d in drugs:
            steps += [(f"allergy_direct:{d}", q_allergy_direct(pid, d)), (f"allergy_cross:{d}", q_allergy_cross(pid, d)),
                      (f"contraindication:{d}", q_contra(pid, d)), (f"interaction:{d}", q_inter(pid, d))]
        return "safety", steps, {"drugs": drugs}
    if labs or W(r"\b(labs?|lab results?|test results?|levels?)\b"):
        lab = labs[0] if labs else None
        return "labs", [("labs", q_labs(pid, lab, bool(lab and W(r"\b(latest|last|recent|current)\b"))))], {}
    if W(r"\ballerg|\breaction"):
        return "allergy", [("allergy", q_allergies(pid))], {}
    if conds and not drugs:
        return "condition", [("has", q_has(pid, conds[0])), ("ruled", q_ruled(pid, conds[0]))], {"cond": conds[0]}
    if drugs:
        return "drug", [("drug", q_drug(pid, drugs[0]))], {"drug": drugs[0]}
    if date:
        return "history", [("history", q_history(pid, date.group()))], {"date": date.group()}
    if W(r"\b(discontinued|stopped|previous\w*|past|used to|former|no longer)\b"):
        return "history", [("history", q_history(pid))], {}
    if W(r"\b(conditions?|diagnos\w*|diseases?|problems?|comorbid\w*)\b"):
        return "conditions", [("conditions", q_conditions(pid))], {}
    if W(r"\b(medications?|meds|drugs?|taking|prescri\w*|regimen|on)\b"):
        return "current", [("current", q_current(pid))], {}
    return "abstain", [], {}


# =========================================================================== grounded answer composition
def _label(nid):
    return G.nodes[nid]["props"].get("name") or nid


def pack(ev, ref, label):
    nodes = [{"id": i, "label": G.nodes[i]["labels"][0], "name": _label(i)} for i in ev["nodes"]]
    edges = [{"id": i, "type": G.edges[i]["type"], "source": G.edges[i]["src"], "target": G.edges[i]["dst"]}
             for i in ev["edges"]]
    path = [f'{_label(e["source"])} -[{e["type"]}]-> {_label(e["target"])}' for e in edges]
    return {"ref": ref, "label": label, "nodes": nodes, "edges": edges, "path": path}


def merge_graph(evs):
    nodes, edges = {}, {}
    for e in evs:
        nodes.update({n["id"]: n for n in e["nodes"]})
        edges.update({x["id"]: x for x in e["edges"]})
    return {"nodes": list(nodes.values()), "edges": list(edges.values())}


class Ans:
    def __init__(self):
        self.ev = []

    def cite(self, res, i, label):
        self.ev.append(pack(res["evidence"][i], len(self.ev) + 1, label))
        return f"[{len(self.ev)}]"


def D(res):
    return [dict(zip(res["columns"], r)) for r in res["rows"]]


def _fmt(d):
    return " ".join(str(x) for x in (d.get("drug"), d.get("dose"), d.get("frequency")) if x)


ABSTAIN = ("I can't answer this from the patient's knowledge graph: no supported query pattern matched. "
           "Try asking about medications, allergies, conditions, labs, or whether a drug is safe.")


def compose(intent, pid, ctx, results, A):
    pn = G.nodes[pid]["props"]["name"]
    R = {r["name"]: r["res"] for r in results}

    def sent(name, fn):
        return [f"{fn(d)} {A.cite(R[name], i, name)}" for i, d in enumerate(D(R[name]))]

    if intent == "current":
        it = sent("current", lambda d: f"{_fmt(d)} (since {d['since']})")
        return f"{pn} is currently taking: " + "; ".join(it) + "." if it else f"No active medications are recorded for {pn}."
    if intent == "history":
        it = sent("history", lambda d: f"{_fmt(d)} ({d['since']} to {d['until'] or 'ongoing'}"
                                       + (f"; {d['reason']}" if d["reason"] else "") + ")")
        head = f"On {ctx['date']}, {pn} was taking: " if ctx.get("date") else f"Discontinued medications for {pn}: "
        return head + "; ".join(it) + "." if it else f"No matching medication records for {pn}."
    if intent == "drug":
        it = sent("drug", lambda d: (f"{_fmt(d)} was discontinued on {d['until']}" + (f" ({d['reason']})" if d["reason"] else "")
                                     + f"; it was started {d['since']}") if d["until"]
                  else f"{pn} is currently taking {_fmt(d)} (since {d['since']})")
        return ". ".join(it) + "." if it else f"No record of {ctx['drug']} for {pn}; nothing in the graph supports it."
    if intent == "allergy":
        it = sent("allergy", lambda d: f"{d['allergen']} ({d['reaction']}, {d['severity']})")
        return f"{pn} is allergic to: " + "; ".join(it) + "." if it else f"No allergies are recorded for {pn} in the graph."
    if intent == "conditions":
        it = sent("conditions", lambda d: f"{d['condition']} ({d['status']}, since {d['since']})")
        return f"Conditions for {pn}: " + "; ".join(it) + "." if it else f"No conditions are recorded for {pn}."
    if intent == "condition":
        c = ctx["cond"]
        if R["has"]["rows"]:
            d = D(R["has"])[0]
            return f"Yes: {pn} has {c} (status {d['status']}, since {d['since']}). {A.cite(R['has'], 0, 'has')}"
        if R["ruled"]["rows"]:
            d = D(R["ruled"])[0]
            return f"No: {c} was ruled out for {pn} on {d['date']}. {A.cite(R['ruled'], 0, 'ruled')}"
        return f"No record of {c} for {pn} in the graph (absence of a record, not a confirmed negative)."
    if intent == "labs":
        it = sent("labs", lambda d: f"{d['test']} {d['value']} {d['unit'] or ''} on {d['date']}".replace("  ", " "))
        return f"Lab values for {pn}: " + "; ".join(it) + "." if it else f"No matching lab results for {pn}."
    if intent == "safety":
        out = []
        for drug in ctx["drugs"]:
            f = []
            f += sent(f"allergy_direct:{drug}", lambda d, dr=drug: f"ALLERGY: {pn} is allergic to {d['allergen']} "
                      f"({d['reaction']}, {d['severity']}); {dr} belongs to class {d['drug_class']}.")
            f += sent(f"allergy_cross:{drug}", lambda d, dr=drug: f"CROSS-REACTIVITY: {pn} is allergic to {d['allergen']} "
                      f"({d['reaction']}, {d['severity']}); {dr} shares the {d['shared_class']} class.")
            f += sent(f"contraindication:{drug}", lambda d, dr=drug: f"CONTRAINDICATED: {dr} with active condition "
                      f"{d['condition']} ({d['severity']}): {d['reason']}.")
            f += sent(f"interaction:{drug}", lambda d, dr=drug: f"INTERACTION ({d['severity']}): {dr} with current "
                      f"medication {d['current_drug']}: {d['effect']}.")
            if f:
                out.append(f"Not recommended without review: {len(f)} safety issue(s) for {drug} in {pn}.\n" + "\n".join(f))
            else:
                out.append(f"No allergy, contraindication, or interaction found in the graph for {drug} in {pn}. "
                           "This is a graph-based check only; clinical judgment is still required.")
        return "\n\n".join(out)
    return ABSTAIN


def ask(pid, question, inject=False):
    if pid not in G.nodes or "Patient" not in G.nodes[pid]["labels"]:
        raise KeyError(pid)
    intent, steps, ctx = plan(pid, question)
    A, results = Ans(), []
    for name, q in steps:
        draft = inject_fault(q) if inject else q
        res, final, trace = run_cypher(draft)
        results.append({"name": name, "draft": draft, "final": final, "trace": trace, "res": res})
    if intent == "abstain":
        text, abstained = ABSTAIN, True
    elif any(r["res"] is None for r in results):
        text, abstained = ("I could not produce a schema-valid query for this question, so I am not answering "
                           "rather than guessing."), True
    else:
        text, abstained = compose(intent, pid, ctx, results, A), False
    return {"intent": intent, "patient": G.nodes[pid]["props"]["name"], "answer": {"text": text, "abstained": abstained},
            "queries": [{"name": r["name"], "draft": r["draft"], "final": r["final"], "trace": r["trace"],
                         "columns": (r["res"] or {}).get("columns", []), "rows": (r["res"] or {}).get("rows", [])}
                        for r in results],
            "evidence": A.ev, "graph": merge_graph(A.ev), "baseline": baseline(pid, question)}


# =========================================================================== baseline: naive vector-style RAG
_tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())


def _build_index():
    docs = [Counter(_tok(c["text"])) for c in G.chunks]
    df = Counter(w for d in docs for w in d)
    n = len(docs)
    idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}
    vecs = []
    for d in docs:
        v = {w: c * idf[w] for w, c in d.items()}
        vecs.append((v, math.sqrt(sum(x * x for x in v.values())) or 1.0))
    return idf, vecs


_IDF, _VECS = _build_index()


def baseline(pid, question, k=3, filter_patient=False):
    """TF-IDF cosine retrieval over record chunks with no negation/temporal logic.
    filter_patient=False: patient-blind (searches every patient's chunks); True: restricted to this patient."""
    q = Counter(w for w in _tok(question) if w in _IDF)
    qv = {w: c * _IDF[w] for w, c in q.items()}
    qn = math.sqrt(sum(x * x for x in qv.values())) or 1.0
    scored = sorted(((sum(qv[w] * v.get(w, 0) for w in qv) / (qn * nrm), i) for i, (v, nrm) in enumerate(_VECS)), reverse=True)
    hits = [{"text": G.chunks[i]["text"], "score": round(s, 3), "patient_id": G.chunks[i]["patient"],
             "same_patient": G.chunks[i]["patient"] == pid} for s, i in [x for x in scored if not filter_patient or G.chunks[x[1]]["patient"] == pid][:k]]
    return {"answer": hits[0]["text"] if hits else "", "hits": hits,
            "foreign_hits": sum(1 for h in hits if not h["same_patient"])}


# =========================================================================== claim verification
def _dose_after(s, drug):
    m = re.search(re.escape(drug) + r"\W{0,3}(\d+(?:\.\d+)?)\s*(mg|mcg|units?|g)\b", s, re.I)
    return f"{m.group(1)} {m.group(2).lower().rstrip('s')}" if m else None


def extract_claims(text):
    claims = []
    for sent in re.split(r"(?<=[.;!?])\s+|\n+", text):
        s, low = sent.strip(), sent.lower()
        if not s:
            continue
        if re.search(r"\b(nkda|no known (drug )?allergies|no (drug )?allergies)\b", low):
            claims.append({"sentence": s, "kind": "no_allergy", "entity": "", "dose": None})
            continue
        E = find_entities(s)
        stopped = bool(re.search(r"\b(discontinued|stopped|ceased|no longer|weaned off)\b", low))
        neg = bool(re.search(r"\b(no|not|denies|without|never|ruled out|negative for|free of)\b", low))
        if "allerg" in low:
            for n in E["classes"] + E["drugs"]:
                claims.append({"sentence": s, "kind": "not_allergic" if neg else "allergy", "entity": n, "dose": None})
            continue
        for d in E["drugs"]:
            cur = re.search(r"\b(currently|taking|takes|on|continues|receiving|active)\b", low)
            kind = "med_stopped" if stopped else "med_not" if neg else "med_current" if cur else "med_ever"
            claims.append({"sentence": s, "kind": kind, "entity": d, "dose": _dose_after(s, d)})
        for c in E["conds"]:
            claims.append({"sentence": s, "kind": "no_condition" if neg and not stopped else "condition",
                           "entity": c, "dose": None})
    return claims


_CLAIM_TXT = {"med_current": "currently takes {e}{d}", "med_ever": "was prescribed {e}{d}", "med_stopped": "stopped {e}",
              "med_not": "is not taking {e}", "allergy": "is allergic to {e}", "not_allergic": "is not allergic to {e}",
              "no_allergy": "has no known allergies", "condition": "has {e}", "no_condition": "does not have {e}"}


def _num(s):
    m = re.match(r"(\d+(?:\.\d+)?)\s*([a-z]+)", (s or "").lower())
    return (float(m.group(1)), m.group(2).rstrip("s")) if m else None


def verify_claim(pid, c):
    k, e = c["kind"], c["entity"]
    queries, rows_all = [], []

    def run(q):
        res, final, _ = run_cypher(q)
        queries.append(final)
        rows_all.append(res)
        return D(res)

    status, why = "unsupported", ""
    if k == "no_allergy":
        r = run(q_allergies(pid))
        status, why = ("contradicted", f"Graph records allergies: {', '.join(x['allergen'] for x in r)}") if r else \
            ("supported", "No allergies recorded (closed-world assumption)")
    elif k in ("allergy", "not_allergic"):
        r = run(q_allergy_name(pid, e))
        if not r and e in _names("Drug"):
            r = run(q_allergy_direct(pid, e))
        if k == "allergy":
            status, why = ("supported", f"Allergy to {r[0]['allergen']} on record ({r[0]['reaction']})") if r else \
                ("unsupported", f"No allergy to {e} found in the graph")
        else:
            status, why = ("contradicted", f"Allergy to {r[0]['allergen']} is on record") if r else \
                ("supported", f"No allergy to {e} on record")
    elif k.startswith("med_"):
        r = run(q_drug(pid, e))
        act = [x for x in r if not x["until"]]
        ended = [x for x in r if x["until"]]
        if k == "med_stopped":
            status, why = ("supported", f"Discontinued {ended[0]['until']}") if ended and not act else \
                ("contradicted", "Still active in the graph") if act else ("unsupported", f"No record of {e}")
        elif k == "med_not":
            status, why = ("contradicted", f"{e} is active ({act[0]['dose']})") if act else ("supported", f"No active {e}")
        else:
            if k == "med_current" and not act and ended:
                status, why = "contradicted", f"{e} was discontinued on {ended[0]['until']} ({ended[0]['reason'] or 'no reason recorded'})"
            elif r:
                row = (act or ended)[0]
                if c["dose"] and _num(c["dose"]) != _num(row["dose"]):
                    status, why = "contradicted", f"Graph records dose {row['dose']}, not {c['dose']}"
                else:
                    status, why = "supported", f"{e} {row['dose']} on record" + (f" (discontinued {row['until']})" if row["until"] else "")
            else:
                status, why = "unsupported", f"No record of {e} for this patient"
    elif k in ("condition", "no_condition"):
        has, ruled = run(q_has(pid, e)), run(q_ruled(pid, e))
        if k == "condition":
            status, why = ("supported", f"{e} on record ({has[0]['status']})") if has else \
                ("contradicted", f"{e} was ruled out on {ruled[0]['date']}") if ruled else \
                ("unsupported", f"No record of {e}")
        else:
            status, why = ("supported", f"{e} was ruled out on {ruled[0]['date']}") if ruled else \
                ("contradicted", f"{e} is on record ({has[0]['status']})") if has else \
                ("supported", f"No record of {e} (closed-world assumption)")
    ev, n = [], 0
    for res in rows_all:
        for x in res["evidence"]:
            n += 1
            ev.append(pack(x, n, k))
    return {**c, "claim": _CLAIM_TXT[k].format(e=e, d=f" {c['dose']}" if c["dose"] else ""), "status": status,
            "reason": why, "cypher": queries, "evidence": ev}


def verify(pid, text):
    if pid not in G.nodes:
        raise KeyError(pid)
    claims = [verify_claim(pid, c) for c in extract_claims(text)]
    cnt = Counter(c["status"] for c in claims)
    tot = len(claims) or 1
    return {"claims": claims, "summary": {"total": len(claims), "supported": cnt["supported"],
                                          "contradicted": cnt["contradicted"], "unsupported": cnt["unsupported"],
                                          "hallucination_rate": round((cnt["contradicted"] + cnt["unsupported"]) / tot, 3)}}


SAMPLES = {
    "P001": "Maria Gonzalez is a 67-year-old woman with type 2 diabetes and hypertension. She is currently taking Metformin 1000 mg twice daily, Lisinopril 20 mg daily and Atorvastatin 20 mg. She has no known allergies. She does not have asthma. She was prescribed Warfarin for atrial fibrillation.",
    "P002": "James O'Connor has atrial fibrillation and heart failure. He is currently taking Warfarin 5 mg daily, Furosemide 40 mg daily and Aspirin 81 mg daily. He is allergic to Codeine. He has a history of type 2 diabetes.",
    "P003": "Aisha Rahman has asthma and depression. She takes Sertraline 100 mg daily and Albuterol as needed. She is allergic to penicillin. She is not allergic to NSAIDs.",
    "P004": "Robert Chen has hyperlipidemia and type 2 diabetes, and had a myocardial infarction in 2023. He takes Clopidogrel 75 mg daily, Atorvastatin 40 mg and Metformin 500 mg twice daily. He is also on Omeprazole. He has heart failure.",
}

def _facts(pid):
    out = {"active": [], "meds": [], "allergies": [], "ruled": [], "labs": []}
    for eid in G.out[pid]:
        e = G.edges[eid]
        n = G.nodes[e["dst"]]["props"]["name"]
        if e["type"] == "HAS_CONDITION" and e["props"].get("status") == "active":
            out["active"].append(n)
        elif e["type"] == "TAKES":
            out["meds"].append((n, e["props"].get("dose", ""), "end" in e["props"]))
        elif e["type"] == "ALLERGIC_TO":
            out["allergies"].append(n)
        elif e["type"] == "RULED_OUT":
            out["ruled"].append(n)
        elif e["type"] == "HAS_LAB":
            out["labs"].append(n)
    return out


def sample_text(pid):
    """Canned summary for P001-P004; for everyone else a graph-derived summary with 3-4 deliberately seeded errors."""
    if pid in SAMPLES:
        return SAMPLES[pid]
    p, f = G.nodes[pid]["props"], _facts(pid)
    he, man = ("He", "man") if p["sex"] == "M" else ("She", "woman")
    cur = [(d, dose) for d, dose, ended in f["meds"] if not ended]
    parts = [f"{p['name']} is a {p['age']}-year-old {man}" + (f" with {' and '.join(c.lower() for c in f['active'][:3])}." if f["active"] else ".")]
    if cur:
        shown = []
        for i, (d, dose) in enumerate(cur[:3]):
            m = re.match(r"(\d+(?:\.\d+)?)\s*(.*)", dose)
            if i == 0 and m:  # seeded error 1: wrong dose
                dose = f"{float(m.group(1)) * 2:g} {m.group(2)}"
            shown.append(f"{d} {dose}")
        parts.append(f"{he} is currently taking {', '.join(shown[:-1]) + ' and ' + shown[-1] if len(shown) > 1 else shown[0]}.")
    taken = {d for d, _, _ in f["meds"]}
    fake = next(d for d in ("Warfarin", "Amiodarone", "Prednisone", "Digoxin") if d not in taken)  # seeded error 2: fabricated drug
    parts.append(f"{he} was prescribed {fake}.")
    parts.append(f"{he} has no known allergies." if f["allergies"] else f"{he} is allergic to penicillin.")  # seeded error 3
    if f["ruled"]:
        parts.append(f"{he} has {f['ruled'][0].lower()}.")  # seeded error 4: a ruled-out diagnosis
    return " ".join(parts)


def suggestions(pid):
    p, f = G.nodes[pid]["props"], _facts(pid)
    he = "he" if p["sex"] == "M" else "she"
    qs = [f"What medications is {he} taking?", f"Which conditions does {he} have?", f"Does {he} have any allergies?"]
    ended = [d for d, _, e in f["meds"] if e]
    if ended:
        qs.append(f"Is {he} still taking {ended[0]}?")
    if f["labs"]:
        qs.append(f"What is {'his' if he == 'he' else 'her'} latest {f['labs'][0]}?")
    if f["ruled"]:
        qs.append(f"Does {he} have {f['ruled'][0].lower()}?")
    for d in ("Ibuprofen", "Tramadol", "Amoxicillin", "Warfarin", "Azithromycin", "Naproxen"):
        if ask(pid, f"Can {he} take {d}?")["answer"]["text"].startswith("Not recommended"):
            qs.append(f"Can {he} take {d}?")
            break
    qs.append("What's the weather like today?")
    return qs


# =========================================================================== benchmark (small synthetic gold set)
GOLD = [
    ("P001", "What medications is she taking?", ["lisinopril", "insulin glargine", "atorvastatin"], ["metformin"]),
    ("P001", "Is she still taking Metformin?", ["discontinued", "2024-05-20"], []),
    ("P001", "Does she have asthma?", ["ruled out"], []),
    ("P001", "Can she take amoxicillin?", ["allerg", "penicillin"], []),
    ("P001", "Is ibuprofen safe?", ["chronic kidney disease stage 4", "lisinopril"], []),
    ("P002", "Can he take ibuprofen?", ["warfarin", "heart failure"], ["peptic"]),
    ("P002", "Can he have tramadol?", ["codeine", "opioid"], []),
    ("P002", "What was he taking on 2024-06-01?", ["aspirin", "warfarin"], []),
    ("P003", "Can she take ibuprofen?", ["allerg", "nsaid"], []),
    ("P003", "Is propranolol safe for her?", ["asthma"], []),
    ("P003", "Should she start tramadol?", ["sertraline", "serotonin"], []),
    ("P003", "Does she have type 2 diabetes?", ["ruled out"], []),
    ("P004", "Does he have heart failure?", ["ruled out"], []),
    ("P004", "What is his latest HbA1c?", ["6.8"], ["7.4"]),
    ("P004", "Can he take azithromycin?", ["macrolide"], []),
    ("P004", "What medications is he on?", ["clopidogrel", "atorvastatin", "metformin"], ["omeprazole"]),
    ("P004", "Can he take omeprazole?", ["clopidogrel"], []),
    ("P001", "What's the weather like today?", None, None),  # must abstain
]


def benchmark():
    rows, g_ok, b_ok, f_ok = [], 0, 0, 0
    for pid, q, want, forbid in GOLD:
        a, b, f = ask(pid, q), baseline(pid, q), baseline(pid, q, filter_patient=True)
        if want is None:
            gok, bok, fok = a["answer"]["abstained"], False, False  # the baselines always answer
        else:
            gt = a["answer"]["text"].lower()
            gok = all(w in gt for w in want) and not any(w in gt for w in forbid)
            bt = " ".join(h["text"] for h in b["hits"]).lower()
            ft = " ".join(h["text"] for h in f["hits"]).lower()
            bok = b["foreign_hits"] == 0 and all(w in bt for w in want) and not any(w in bt for w in forbid)
            fok = all(w in ft for w in want) and not any(w in ft for w in forbid)
        g_ok, b_ok, f_ok = g_ok + gok, b_ok + bok, f_ok + fok
        rows.append({"patient": pid, "question": q, "expect_abstain": want is None, "graph_ok": gok,
                     "baseline_blind_ok": bok, "baseline_filtered_ok": fok, "answer": a["answer"]["text"],
                     "baseline_answer": b["answer"], "baseline_foreign_hits": b["foreign_hits"]})
    return {"total": len(GOLD), "graph_correct": g_ok, "baseline_blind_correct": b_ok, "baseline_filtered_correct": f_ok,
            "rows": rows,
            "note": ("Tiny synthetic set written alongside the planner, so graph accuracy here is a smoke test, not "
                     "evidence for the 95% target. A baseline answer counts as correct if its top-3 chunks contain every "
                     "expected fact and no forbidden (stale/negated) fact; the patient-blind variant must also retrieve "
                     "only the selected patient's chunks.")}

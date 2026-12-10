"""FastAPI backend for MedGraph-RAG. Serves the JSON API and the static frontend."""
import os

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import pipeline as P

app = FastAPI(title="MedGraph-RAG", version="1.0")


class AskIn(BaseModel):
    patient_id: str
    question: str
    inject_fault: bool = False


class VerifyIn(BaseModel):
    patient_id: str
    text: str


class CypherIn(BaseModel):
    query: str


def _patient(pid):
    if pid not in P.G.nodes or "Patient" not in P.G.nodes[pid]["labels"]:
        raise HTTPException(404, f"Unknown patient {pid}")


@app.get("/api/patients")
def patients():
    out = []
    for pid in P.G.by_label["Patient"]:
        n = P.G.nodes[pid]["props"]
        c = {}
        for eid in P.G.out[pid]:
            t = P.G.edges[eid]["type"]
            c[t] = c.get(t, 0) + 1
        out.append({**n, "conditions": c.get("HAS_CONDITION", 0), "ruled_out": c.get("RULED_OUT", 0),
                    "medications": c.get("TAKES", 0), "allergies": c.get("ALLERGIC_TO", 0), "labs": c.get("HAS_LAB", 0)})
    return {"patients": out, "nodes": len(P.G.nodes), "edges": len(P.G.edges)}


@app.get("/api/schema")
def schema():
    s = P.G.schema
    return {"labels": {k: sorted(v) for k, v in s["labels"].items()},
            "relationships": {k: {"props": sorted(v["props"]), "ends": sorted(v["ends"])} for k, v in s["rels"].items()}}


@app.get("/api/graph/{pid}")
def graph(pid: str):
    """Patient neighbourhood (2 hops through drugs to their classes) for visualisation."""
    _patient(pid)
    nodes, edges = {}, {}

    def add_edge(e):
        edges[e["id"]] = {"id": e["id"], "type": e["type"], "source": e["src"], "target": e["dst"]}
        for nid in (e["src"], e["dst"]):
            nodes[nid] = {"id": nid, "label": P.G.nodes[nid]["labels"][0], "name": P._label(nid)}

    nodes[pid] = {"id": pid, "label": "Patient", "name": P._label(pid)}
    for eid in P.G.out[pid]:
        e = P.G.edges[eid]
        add_edge(e)
        for e2 in P.G.out[e["dst"]]:
            if P.G.edges[e2]["type"] == "IN_CLASS":
                add_edge(P.G.edges[e2])
    return {"nodes": list(nodes.values()), "edges": list(edges.values())}


@app.post("/api/ask")
def ask(body: AskIn):
    _patient(body.patient_id)
    return P.ask(body.patient_id, body.question, body.inject_fault)


@app.post("/api/verify")
def verify(body: VerifyIn):
    _patient(body.patient_id)
    return P.verify(body.patient_id, body.text)


@app.get("/api/sample/{pid}")
def sample(pid: str):
    _patient(pid)
    return {"text": P.sample_text(pid)}


@app.get("/api/suggest/{pid}")
def suggest(pid: str):
    _patient(pid)
    return {"questions": P.suggestions(pid)}


@app.get("/api/benchmark")
def benchmark():
    return P.benchmark()


@app.post("/api/cypher")
def cypher(body: CypherIn):
    """Raw read-only Cypher sandbox (runs through the same validate + self-repair loop)."""
    res, final, trace = P.run_cypher(body.query)
    return {"result": res and {"columns": res["columns"], "rows": res["rows"]}, "final_query": final, "trace": trace}


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "..", "..", "frontend"), html=True), name="ui")

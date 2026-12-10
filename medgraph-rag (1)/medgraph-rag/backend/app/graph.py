"""In-memory property graph + ingestion of EHR tables (slide 6: patient-specific knowledge graph)."""
import csv
import os
from collections import defaultdict

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def _clean(props):
    return {k: v for k, v in props.items() if v not in ("", None)}


class Graph:
    def __init__(self):
        self.nodes, self.edges = {}, {}
        self.out, self.inn = defaultdict(list), defaultdict(list)
        self.by_label = defaultdict(list)
        self.chunks = []  # narrative text per fact -> used only by the vector-RAG baseline
        self._n, self._schema = 0, None

    def add_node(self, nid, label, **props):
        if nid not in self.nodes:
            self.nodes[nid] = {"id": nid, "labels": [label], "props": _clean(props)}
            self.by_label[label].append(nid)
        return nid

    def add_edge(self, src, typ, dst, **props):
        if src not in self.nodes or dst not in self.nodes:
            raise ValueError(f"Edge {src}-[{typ}]->{dst} references a missing node")
        self._n += 1
        e = {"id": f"e{self._n}", "type": typ, "src": src, "dst": dst, "props": _clean(props)}
        self.edges[e["id"]] = e
        self.out[src].append(e["id"])
        self.inn[dst].append(e["id"])
        return e["id"]

    def chunk(self, pid, text):
        self.chunks.append({"patient": pid, "text": text})

    def neighbors(self, nid, direction):
        if direction in ("out", "any"):
            for eid in self.out[nid]:
                e = self.edges[eid]
                yield e, e["dst"]
        if direction in ("in", "any"):
            for eid in self.inn[nid]:
                e = self.edges[eid]
                yield e, e["src"]

    @property
    def schema(self):
        if self._schema is None:
            labels, rels = defaultdict(set), {}
            for n in self.nodes.values():
                for l in n["labels"]:
                    labels[l] |= set(n["props"])
            for e in self.edges.values():
                r = rels.setdefault(e["type"], {"props": set(), "ends": set()})
                r["props"] |= set(e["props"])
                r["ends"].add((self.nodes[e["src"]]["labels"][0], self.nodes[e["dst"]]["labels"][0]))
            self._schema = {"labels": dict(labels), "rels": rels}
        return self._schema


def _rows(name):
    with open(os.path.join(DATA, name), newline="", encoding="utf-8") as f:
        return [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def _num(s):
    return float(s) if "." in s else int(s)


def build_graph():
    g = Graph()
    # --- clinical ontology (drug classes, contraindications, interactions)
    for r in _rows("drugs.csv"):
        d, c = f"drug:{r['name']}", f"class:{r['class']}"
        g.add_node(d, "Drug", name=r["name"])
        g.add_node(c, "DrugClass", name=r["class"])
        g.add_edge(d, "IN_CLASS", c)
    for r in _rows("contraindications.csv"):
        c = f"cond:{r['condition']}"
        g.add_node(c, "Condition", name=r["condition"])
        g.add_edge(f"drug:{r['drug']}", "CONTRAINDICATED_IN", c, severity=r["severity"], reason=r["reason"])
    for r in _rows("interactions.csv"):
        g.add_edge(f"drug:{r['drug_a']}", "INTERACTS_WITH", f"drug:{r['drug_b']}",
                   severity=r["severity"], effect=r["effect"])

    # --- patient EHR tables -> patient subgraphs (+ narrative chunks for the baseline)
    names = {}
    for r in _rows("patients.csv"):
        g.add_node(r["id"], "Patient", id=r["id"], name=r["name"], age=int(r["age"]), sex=r["sex"])
        names[r["id"]] = r["name"]
        g.chunk(r["id"], f"{r['name']} is a {r['age']}-year-old patient (sex {r['sex']}).")
    for r in _rows("conditions.csv"):
        pid, c, n = r["patient_id"], f"cond:{r['condition']}", names[r["patient_id"]]
        g.add_node(c, "Condition", name=r["condition"])
        if r["ruled_out"] == "1":
            g.add_edge(pid, "RULED_OUT", c, date=r["date"])
            g.chunk(pid, f"{n} has no history of {r['condition']}; it was ruled out on {r['date']}.")
        else:
            g.add_edge(pid, "HAS_CONDITION", c, status=r["status"], since=r["date"])
            g.chunk(pid, f"{n} has {r['condition']} (status {r['status']}, since {r['date']}).")
    for r in _rows("medications.csv"):
        pid, n = r["patient_id"], names[r["patient_id"]]
        g.add_edge(pid, "TAKES", f"drug:{r['drug']}", dose=r["dose"], frequency=r["frequency"],
                   start=r["start"], end=r["end"], reason_stopped=r["reason_stopped"])
        t = f"{n} was prescribed {r['drug']} {r['dose']} {r['frequency']} starting {r['start']}."
        if r["end"]:
            t += f" It was discontinued on {r['end']} ({r['reason_stopped']})."
        g.chunk(pid, t)
    for r in _rows("allergies.csv"):
        pid, n = r["patient_id"], names[r["patient_id"]]
        g.add_edge(pid, "ALLERGIC_TO", f"{'drug' if r['kind'] == 'drug' else 'class'}:{r['allergen']}",
                   reaction=r["reaction"], severity=r["severity"])
        g.chunk(pid, f"{n} is allergic to {r['allergen']} ({r['kind']}): {r['reaction']}, {r['severity']}.")
    for r in _rows("labs.csv"):
        pid, n = r["patient_id"], names[r["patient_id"]]
        lid = f"lab:{pid}:{r['test']}:{r['date']}"
        g.add_node(lid, "Lab", name=r["test"], value=_num(r["value"]), unit=r["unit"], date=r["date"])
        g.add_edge(pid, "HAS_LAB", lid)
        g.chunk(pid, f"{n} lab {r['test']} = {r['value']} {r['unit']} on {r['date']}.")
    return g

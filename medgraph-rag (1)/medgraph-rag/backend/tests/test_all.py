import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.pipeline import G, SAMPLES, ask, benchmark, run_cypher, sample_text, suggestions, verify


def test_engine_basic():
    res, _, _ = run_cypher("MATCH (p:Patient {id:'P001'})-[t:TAKES]->(d:Drug) WHERE t.end IS NULL "
                           "RETURN d.name AS drug ORDER BY d.name")
    assert [r[0] for r in res["rows"]] == ["Atorvastatin", "Insulin Glargine", "Lisinopril"]
    assert res["evidence"][0]["edges"]  # evidence lineage present


def test_aggregation_and_distinct():
    res, _, _ = run_cypher("MATCH (p:Patient)-[:TAKES]->(d:Drug) RETURN p.name AS who, count(*) AS n ORDER BY n DESC")
    import csv
    n = len(list(csv.DictReader(open(os.path.join(os.path.dirname(__file__), '..', 'data', 'medications.csv')))))
    assert sum(r[1] for r in res["rows"]) == n


def test_repair_labels_rels_props():
    res, _, trace = run_cypher("MATCH (p:Patient {id:'P001'})-[t:PRESCRIBED]->(d:Medication) RETURN d.drug_name AS drug")
    assert res and len(res["rows"]) == 4
    assert sum(s["type"] == "repair" for s in trace) == 3


def test_repair_direction():
    res, _, trace = run_cypher("MATCH (p:Patient {id:'P001'})<-[t:TAKES]-(d:Drug) RETURN d.name AS drug")
    assert res and len(res["rows"]) == 4 and any("Flipped" in s["detail"] for s in trace)


def test_unrepairable_is_refused():
    res, _, trace = run_cypher("MATCH (x:Banana) RETURN x")
    assert res is None and trace[-1]["type"] == "error"
    res, _, _ = run_cypher("MATCH (p:Patient) RETURN p.name AS n; DROP")
    assert res is None


def test_fault_injection_same_answer():
    clean = ask("P003", "Can she take ibuprofen?")
    faulty = ask("P003", "Can she take ibuprofen?", inject=True)
    assert clean["answer"]["text"] == faulty["answer"]["text"]
    assert any(s["type"] == "repair" for q in faulty["queries"] for s in q["trace"])


def test_temporal_and_negation():
    assert "peptic" not in ask("P002", "Can he take ibuprofen?")["answer"]["text"].lower()   # resolved condition
    assert "omeprazole" not in ask("P004", "What medications is he on?")["answer"]["text"].lower()  # discontinued
    assert "ruled out" in ask("P001", "Does she have asthma?")["answer"]["text"]


def test_abstains_when_unsupported():
    assert ask("P001", "What's the weather like today?")["answer"]["abstained"]


def test_verifier_flags_fabrications():
    v = verify("P001", SAMPLES["P001"])
    by = {(c["kind"], c["entity"]): c["status"] for c in v["claims"]}
    assert by[("med_current", "Metformin")] == "contradicted"
    assert by[("med_current", "Lisinopril")] == "contradicted"      # wrong dose
    assert by[("no_allergy", "")] == "contradicted"
    assert by[("no_condition", "Asthma")] == "supported"
    assert by[("med_ever", "Warfarin")] == "unsupported"
    assert by[("condition", "Hypertension")] == "supported"


def test_benchmark():
    b = benchmark()
    assert b["graph_correct"] == b["total"]
    assert b["baseline_blind_correct"] < b["graph_correct"] and b["baseline_filtered_correct"] < b["graph_correct"]


def test_scale_100():
    import csv
    for f in ("patients", "conditions", "medications", "allergies", "labs", "drugs", "contraindications", "interactions"):
        assert len(list(csv.DictReader(open(os.path.join(os.path.dirname(__file__), "..", "data", f + ".csv"))))) >= 100, f
    assert len(G.by_label["Patient"]) == 100 and len(G.by_label["Drug"]) == 100


def test_every_patient_usable():
    for pid in G.by_label["Patient"]:
        a = ask(pid, "What medications is he taking?")
        assert not a["answer"]["abstained"], pid
        v = verify(pid, sample_text(pid))
        assert v["summary"]["total"] >= 3 and v["summary"]["contradicted"] + v["summary"]["unsupported"] >= 2, pid
        assert len(suggestions(pid)) >= 4


def test_generated_patients_have_no_unsafe_current_drugs():
    # generator promise: nobody is prescribed a drug they are allergic to or that is contraindicated for an active condition
    res, _, _ = run_cypher("MATCH (p:Patient)-[h:HAS_CONDITION]->(c:Condition)<-[:CONTRAINDICATED_IN]-(d:Drug)<-[t:TAKES]-(p) "
                           "WHERE h.status = 'active' RETURN p.id AS pid, d.name AS drug")
    generated = [r for r in res["rows"] if r[0] not in ("P001", "P002", "P003", "P004")]
    assert generated == []

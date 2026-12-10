"""Expand the synthetic EHR tables to 100 patients / 100 drugs / 100 contraindications / 100 interactions.

Deterministic (seed 42) and idempotent: P001-P004 rows are read from the existing CSVs and kept as-is, everything
else is regenerated.  Run:  python scripts/generate_data.py
Generated patients never receive a drug that is contraindicated for one of their active conditions, that they are
allergic to (directly or by class), or that has a *major* interaction with another of their drugs.
"""
import csv
import datetime as dt
import os
import random

rnd = random.Random(42)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
BASE = {"P001", "P002", "P003", "P004"}
END = "2025-10-31"


def read(name):
    with open(os.path.join(DATA, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(name, fields, rows):
    with open(os.path.join(DATA, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def rdate(a, b):
    d0 = dt.date.fromisoformat(a)
    return (d0 + dt.timedelta(days=rnd.randint(0, max((dt.date.fromisoformat(b) - d0).days, 0)))).isoformat()


def plus(d, days):
    return (dt.date.fromisoformat(d) + dt.timedelta(days=days)).isoformat()


# ------------------------------------------------------------------ drugs (exactly 100)
DRUG_TXT = """ACE Inhibitor: Lisinopril, Enalapril, Ramipril, Captopril
ARB: Losartan, Valsartan, Olmesartan
Beta Blocker: Propranolol, Metoprolol, Atenolol, Carvedilol, Bisoprolol
Calcium Channel Blocker: Amlodipine, Diltiazem, Verapamil, Nifedipine
Statin: Atorvastatin, Simvastatin, Rosuvastatin, Pravastatin
Biguanide: Metformin
Sulfonylurea: Glipizide, Glimepiride
SGLT2 Inhibitor: Empagliflozin, Dapagliflozin
DPP-4 Inhibitor: Sitagliptin
GLP-1 Agonist: Liraglutide, Semaglutide
Basal Insulin: Insulin Glargine, Insulin Detemir
NSAID: Ibuprofen, Naproxen, Aspirin, Diclofenac, Celecoxib, Ketorolac
Penicillin: Amoxicillin, Penicillin V, Ampicillin
Cephalosporin: Cephalexin, Cefuroxime, Ceftriaxone
Macrolide: Azithromycin, Clarithromycin, Erythromycin
Fluoroquinolone: Ciprofloxacin, Levofloxacin
Tetracycline: Doxycycline, Minocycline
Sulfonamide: Sulfamethoxazole
Anticoagulant: Warfarin, Apixaban, Rivaroxaban
Antiplatelet: Clopidogrel, Ticagrelor
PPI: Omeprazole, Pantoprazole, Esomeprazole
H2 Blocker: Famotidine
SSRI: Sertraline, Fluoxetine, Citalopram, Escitalopram
SNRI: Venlafaxine, Duloxetine
Tricyclic Antidepressant: Amitriptyline
Benzodiazepine: Diazepam, Lorazepam, Alprazolam
Opioid: Tramadol, Codeine, Morphine, Oxycodone, Hydrocodone
Loop Diuretic: Furosemide, Bumetanide
Thiazide Diuretic: Hydrochlorothiazide, Chlorthalidone
Potassium-Sparing Diuretic: Spironolactone
Beta-2 Agonist: Albuterol, Salmeterol
Corticosteroid: Prednisone, Dexamethasone, Methylprednisolone
Thyroid Hormone: Levothyroxine
Anticonvulsant: Gabapentin, Levetiracetam, Carbamazepine
Antipsychotic: Quetiapine, Risperidone, Olanzapine
Antihistamine: Cetirizine, Loratadine
Leukotriene Antagonist: Montelukast
Bisphosphonate: Alendronate
Antiviral: Acyclovir, Oseltamivir
Antifungal: Fluconazole
Antiarrhythmic: Amiodarone, Digoxin"""
CLASS = {}
for line in DRUG_TXT.splitlines():
    c, ds = line.split(": ")
    for d in ds.split(", "):
        CLASS[d] = c
assert len(CLASS) == 100, len(CLASS)

DOSE_TXT = """Lisinopril|10 mg|daily;Enalapril|10 mg|twice daily;Ramipril|5 mg|daily;Captopril|25 mg|three times daily;Losartan|50 mg|daily;Valsartan|80 mg|daily;Olmesartan|20 mg|daily;Propranolol|40 mg|twice daily;Metoprolol|50 mg|twice daily;Atenolol|50 mg|daily;Carvedilol|12.5 mg|twice daily;Bisoprolol|5 mg|daily;Amlodipine|5 mg|daily;Diltiazem|120 mg|daily;Verapamil|120 mg|daily;Nifedipine|30 mg|daily;Atorvastatin|20 mg|nightly;Simvastatin|20 mg|nightly;Rosuvastatin|10 mg|daily;Pravastatin|40 mg|nightly;Metformin|500 mg|twice daily;Glipizide|5 mg|daily;Glimepiride|2 mg|daily;Empagliflozin|10 mg|daily;Dapagliflozin|10 mg|daily;Sitagliptin|100 mg|daily;Liraglutide|1.2 mg|daily;Semaglutide|0.5 mg|weekly;Insulin Glargine|20 units|nightly;Insulin Detemir|18 units|nightly;Ibuprofen|400 mg|three times daily;Naproxen|500 mg|twice daily;Aspirin|81 mg|daily;Diclofenac|50 mg|twice daily;Celecoxib|200 mg|daily;Ketorolac|10 mg|as needed;Amoxicillin|500 mg|three times daily;Penicillin V|500 mg|four times daily;Ampicillin|500 mg|four times daily;Cephalexin|500 mg|four times daily;Cefuroxime|500 mg|twice daily;Ceftriaxone|1 g|daily;Azithromycin|500 mg|once;Clarithromycin|500 mg|twice daily;Erythromycin|500 mg|four times daily;Ciprofloxacin|500 mg|twice daily;Levofloxacin|750 mg|daily;Doxycycline|100 mg|twice daily;Minocycline|100 mg|twice daily;Sulfamethoxazole|800 mg|twice daily;Warfarin|5 mg|daily;Apixaban|5 mg|twice daily;Rivaroxaban|20 mg|daily;Clopidogrel|75 mg|daily;Ticagrelor|90 mg|twice daily;Omeprazole|20 mg|daily;Pantoprazole|40 mg|daily;Esomeprazole|40 mg|daily;Famotidine|20 mg|twice daily;Sertraline|50 mg|daily;Fluoxetine|20 mg|daily;Citalopram|20 mg|daily;Escitalopram|10 mg|daily;Venlafaxine|75 mg|daily;Duloxetine|60 mg|daily;Amitriptyline|25 mg|nightly;Diazepam|5 mg|as needed;Lorazepam|1 mg|as needed;Alprazolam|0.5 mg|as needed;Tramadol|50 mg|as needed;Codeine|30 mg|as needed;Morphine|15 mg|as needed;Oxycodone|5 mg|as needed;Hydrocodone|5 mg|as needed;Furosemide|40 mg|daily;Bumetanide|1 mg|daily;Hydrochlorothiazide|25 mg|daily;Chlorthalidone|25 mg|daily;Spironolactone|25 mg|daily;Albuterol|90 mcg|as needed;Salmeterol|50 mcg|twice daily;Prednisone|10 mg|daily;Dexamethasone|4 mg|daily;Methylprednisolone|8 mg|daily;Levothyroxine|75 mcg|daily;Gabapentin|300 mg|three times daily;Levetiracetam|500 mg|twice daily;Carbamazepine|200 mg|twice daily;Quetiapine|100 mg|nightly;Risperidone|2 mg|daily;Olanzapine|10 mg|nightly;Cetirizine|10 mg|daily;Loratadine|10 mg|daily;Montelukast|10 mg|nightly;Alendronate|70 mg|weekly;Acyclovir|800 mg|five times daily;Oseltamivir|75 mg|twice daily;Fluconazole|150 mg|once;Amiodarone|200 mg|daily;Digoxin|0.125 mg|daily"""
DOSE = {d: (a, f) for d, a, f in (x.split("|") for x in DOSE_TXT.split(";"))}
assert set(DOSE) == set(CLASS)

# ------------------------------------------------------------------ contraindications (exactly 100)
CKD = "Chronic Kidney Disease Stage 4"
R = dict(AKI="NSAIDs can precipitate acute kidney injury", HF="fluid retention and decompensation",
         GI="risk of GI bleeding and ulcer recurrence", CV="increased cardiovascular thrombotic risk",
         BR="beta-blockade can trigger bronchospasm", RESP="respiratory depression", QT="QT prolongation and torsades risk",
         K="risk of hyperkalemia", LAC="risk of lactic acidosis", HYPO="increased risk of hypoglycemia",
         LIV="hepatotoxicity risk in impaired liver function", ACC="drug accumulation in renal impairment",
         BLEED="increased bleeding risk", SEIZ="lowers seizure threshold", GLU="causes hyperglycemia",
         BONE="reduces bone density", INO="negative inotropic effect worsens heart failure",
         GOUT="raises uric acid and can precipitate gout", UTI="increased risk of urinary and genital infections",
         PANC="risk of pancreatitis", MORT="increased mortality in elderly patients with dementia",
         URET="anticholinergic urinary retention", ARR="pro-arrhythmic effect", THY="can precipitate thyrotoxicosis",
         ESO="esophageal irritation", ASA="may trigger NSAID-exacerbated respiratory disease",
         SED="prolonged sedation with impaired hepatic metabolism", EFF="reduced efficacy at low eGFR")
ORIG_CONTRA = read("contraindications.csv")[:10]
NEW_CONTRA = [
    ("Diclofenac", CKD, "major", "AKI"), ("Diclofenac", "Heart Failure", "major", "HF"), ("Diclofenac", "Peptic Ulcer Disease", "major", "GI"),
    ("Diclofenac", "Coronary Artery Disease", "major", "CV"), ("Ketorolac", CKD, "major", "AKI"), ("Ketorolac", "Peptic Ulcer Disease", "major", "GI"),
    ("Ketorolac", "Heart Failure", "major", "HF"), ("Ketorolac", "Intracranial Hemorrhage", "major", "BLEED"), ("Celecoxib", CKD, "moderate", "AKI"),
    ("Celecoxib", "Heart Failure", "moderate", "HF"), ("Celecoxib", "Coronary Artery Disease", "major", "CV"), ("Ibuprofen", "Asthma", "moderate", "ASA"),
    ("Naproxen", "Asthma", "moderate", "ASA"), ("Aspirin", "Asthma", "moderate", "ASA"), ("Aspirin", "Intracranial Hemorrhage", "major", "BLEED"),
    ("Ibuprofen", "Intracranial Hemorrhage", "major", "BLEED"), ("Ibuprofen", "Coronary Artery Disease", "moderate", "CV"), ("Naproxen", "Cirrhosis", "major", "BLEED"),
    ("Atenolol", "Asthma", "moderate", "BR"), ("Carvedilol", "Asthma", "major", "BR"), ("Metoprolol", "Asthma", "moderate", "BR"), ("Bisoprolol", "Asthma", "moderate", "BR"),
    ("Propranolol", "COPD", "moderate", "BR"), ("Carvedilol", "COPD", "moderate", "BR"), ("Metformin", "Cirrhosis", "major", "LAC"),
    ("Empagliflozin", CKD, "moderate", "EFF"), ("Dapagliflozin", CKD, "moderate", "EFF"), ("Empagliflozin", "Urinary Tract Infection", "moderate", "UTI"),
    ("Dapagliflozin", "Urinary Tract Infection", "moderate", "UTI"), ("Glipizide", CKD, "moderate", "HYPO"), ("Glimepiride", CKD, "moderate", "HYPO"),
    ("Glipizide", "Cirrhosis", "moderate", "HYPO"), ("Glimepiride", "Cirrhosis", "moderate", "HYPO"), ("Liraglutide", "Pancreatitis", "major", "PANC"),
    ("Semaglutide", "Pancreatitis", "major", "PANC"), ("Hydrochlorothiazide", "Gout", "moderate", "GOUT"), ("Chlorthalidone", "Gout", "moderate", "GOUT"),
    ("Furosemide", "Gout", "moderate", "GOUT"), ("Bumetanide", "Gout", "moderate", "GOUT"), ("Hydrochlorothiazide", CKD, "moderate", "EFF"),
    ("Chlorthalidone", CKD, "moderate", "EFF"), ("Enalapril", CKD, "moderate", "K"), ("Ramipril", CKD, "moderate", "K"), ("Captopril", CKD, "moderate", "K"),
    ("Losartan", CKD, "moderate", "K"), ("Valsartan", CKD, "moderate", "K"), ("Olmesartan", CKD, "moderate", "K"), ("Verapamil", "Heart Failure", "major", "INO"),
    ("Diltiazem", "Heart Failure", "major", "INO"), ("Nifedipine", "Heart Failure", "moderate", "INO"), ("Amiodarone", "Hyperthyroidism", "major", "THY"),
    ("Amiodarone", "Hypothyroidism", "moderate", "can cause or worsen thyroid dysfunction"), ("Amiodarone", "Cirrhosis", "major", "LIV"), ("Digoxin", CKD, "moderate", "ACC"),
    ("Diazepam", "COPD", "major", "RESP"), ("Lorazepam", "COPD", "moderate", "RESP"), ("Alprazolam", "COPD", "moderate", "RESP"), ("Diazepam", "Cirrhosis", "moderate", "SED"),
    ("Morphine", "COPD", "major", "RESP"), ("Oxycodone", "COPD", "major", "RESP"), ("Hydrocodone", "COPD", "moderate", "RESP"), ("Codeine", "COPD", "moderate", "RESP"),
    ("Tramadol", "Epilepsy", "major", "SEIZ"), ("Morphine", CKD, "major", "ACC"), ("Tramadol", CKD, "moderate", "ACC"), ("Oxycodone", "Cirrhosis", "moderate", "SED"),
    ("Amitriptyline", "Atrial Fibrillation", "moderate", "ARR"), ("Amitriptyline", "Benign Prostatic Hyperplasia", "moderate", "URET"), ("Amitriptyline", "Epilepsy", "moderate", "SEIZ"),
    ("Venlafaxine", "Hypertension", "moderate", "can raise blood pressure"), ("Duloxetine", "Cirrhosis", "major", "LIV"), ("Citalopram", "Long QT Syndrome", "major", "QT"),
    ("Escitalopram", "Long QT Syndrome", "major", "QT"), ("Quetiapine", "Long QT Syndrome", "moderate", "QT"), ("Risperidone", "Dementia", "major", "MORT"),
    ("Quetiapine", "Dementia", "major", "MORT"), ("Olanzapine", "Dementia", "major", "MORT"), ("Olanzapine", "Type 2 Diabetes", "moderate", "GLU"),
    ("Quetiapine", "Type 2 Diabetes", "moderate", "GLU"), ("Azithromycin", "Long QT Syndrome", "major", "QT"), ("Clarithromycin", "Long QT Syndrome", "major", "QT"),
    ("Erythromycin", "Long QT Syndrome", "major", "QT"), ("Levofloxacin", "Long QT Syndrome", "major", "QT"), ("Ciprofloxacin", "Long QT Syndrome", "moderate", "QT"),
    ("Fluconazole", "Long QT Syndrome", "moderate", "QT"), ("Ciprofloxacin", "Epilepsy", "moderate", "SEIZ"), ("Levofloxacin", "Epilepsy", "moderate", "SEIZ"),
    ("Sulfamethoxazole", CKD, "major", "ACC"), ("Fluconazole", "Cirrhosis", "moderate", "LIV"), ("Acyclovir", CKD, "moderate", "ACC"),
    ("Prednisone", "Type 2 Diabetes", "moderate", "GLU"), ("Dexamethasone", "Type 2 Diabetes", "moderate", "GLU"), ("Methylprednisolone", "Type 2 Diabetes", "moderate", "GLU"),
    ("Prednisone", "Peptic Ulcer Disease", "moderate", "GI"), ("Prednisone", "Osteoporosis", "moderate", "BONE"), ("Dexamethasone", "Osteoporosis", "moderate", "BONE"),
    ("Warfarin", "Intracranial Hemorrhage", "major", "BLEED"), ("Apixaban", "Intracranial Hemorrhage", "major", "BLEED"), ("Rivaroxaban", "Intracranial Hemorrhage", "major", "BLEED"),
    ("Clopidogrel", "Intracranial Hemorrhage", "major", "BLEED"), ("Ticagrelor", "Intracranial Hemorrhage", "major", "BLEED"), ("Ticagrelor", "Peptic Ulcer Disease", "moderate", "BLEED"),
    ("Rivaroxaban", CKD, "major", "ACC"), ("Apixaban", CKD, "moderate", "ACC"), ("Warfarin", "Cirrhosis", "major", "BLEED"), ("Rivaroxaban", "Cirrhosis", "major", "BLEED"),
    ("Apixaban", "Cirrhosis", "major", "BLEED"), ("Levothyroxine", "Hyperthyroidism", "major", "THY"), ("Alendronate", "GERD", "moderate", "ESO"),
    ("Alendronate", CKD, "major", "ACC"), ("Alendronate", "Peptic Ulcer Disease", "moderate", "ESO"), ("Famotidine", CKD, "moderate", "ACC"),
    ("Pravastatin", "Cirrhosis", "major", "LIV"), ("Simvastatin", "Cirrhosis", "major", "LIV"), ("Rosuvastatin", "Cirrhosis", "major", "LIV"),
    ("Atorvastatin", "Cirrhosis", "major", "LIV"), ("Rosuvastatin", CKD, "moderate", "ACC"), ("Gabapentin", CKD, "moderate", "ACC"),
    ("Levetiracetam", CKD, "moderate", "ACC"), ("Carbamazepine", "Cirrhosis", "moderate", "LIV"),
]
orig_pairs = {(r["drug"], r["condition"]) for r in ORIG_CONTRA}
NEW_CONTRA = [x for x in NEW_CONTRA if (x[0], x[1]) not in orig_pairs and x[0] in CLASS]
assert len({(x[0], x[1]) for x in NEW_CONTRA}) == len(NEW_CONTRA)
NEW_CONTRA = rnd.sample(NEW_CONTRA, 90)
contra = ORIG_CONTRA + [{"drug": d, "condition": c, "severity": s, "reason": R.get(k, k)} for d, c, s, k in NEW_CONTRA]
assert len(contra) == 100
CONTRA = {(r["drug"], r["condition"]) for r in contra}

# ------------------------------------------------------------------ interactions (exactly 100)
W = "Warfarin"
ORIG_INTER = read("interactions.csv")[:11]
NEW_INTER = [
    (W, "Ciprofloxacin", "moderate", "elevated INR"), (W, "Fluconazole", "major", "elevated INR"), (W, "Amiodarone", "major", "elevated INR and bleeding"),
    (W, "Clarithromycin", "major", "elevated INR"), (W, "Erythromycin", "moderate", "elevated INR"), (W, "Sulfamethoxazole", "major", "elevated INR"),
    (W, "Diclofenac", "major", "increased bleeding risk"), (W, "Ketorolac", "major", "increased bleeding risk"), (W, "Celecoxib", "moderate", "increased bleeding risk"),
    (W, "Fluoxetine", "moderate", "increased bleeding risk"), (W, "Citalopram", "moderate", "increased bleeding risk"), (W, "Escitalopram", "moderate", "increased bleeding risk"),
    (W, "Clopidogrel", "major", "increased bleeding risk"), (W, "Levothyroxine", "moderate", "altered INR"), (W, "Doxycycline", "moderate", "elevated INR"),
    (W, "Carbamazepine", "moderate", "reduced anticoagulant effect"),
    ("Apixaban", "Aspirin", "major", "increased bleeding risk"), ("Apixaban", "Ibuprofen", "major", "increased bleeding risk"), ("Apixaban", "Naproxen", "major", "increased bleeding risk"),
    ("Apixaban", "Clopidogrel", "major", "increased bleeding risk"), ("Apixaban", "Diclofenac", "major", "increased bleeding risk"), ("Apixaban", "Ketorolac", "major", "increased bleeding risk"),
    ("Apixaban", "Fluconazole", "moderate", "increased anticoagulant exposure"), ("Apixaban", "Carbamazepine", "moderate", "reduced anticoagulant effect"),
    ("Rivaroxaban", "Aspirin", "major", "increased bleeding risk"), ("Rivaroxaban", "Ibuprofen", "major", "increased bleeding risk"), ("Rivaroxaban", "Naproxen", "major", "increased bleeding risk"),
    ("Rivaroxaban", "Clopidogrel", "major", "increased bleeding risk"), ("Rivaroxaban", "Clarithromycin", "major", "increased anticoagulant exposure"),
    ("Rivaroxaban", "Carbamazepine", "moderate", "reduced anticoagulant effect"), ("Clopidogrel", "Esomeprazole", "moderate", "reduced antiplatelet effect"),
    ("Clopidogrel", "Aspirin", "moderate", "increased bleeding risk"),
    ("Enalapril", "Spironolactone", "major", "hyperkalemia"), ("Ramipril", "Spironolactone", "major", "hyperkalemia"), ("Losartan", "Spironolactone", "major", "hyperkalemia"),
    ("Valsartan", "Spironolactone", "major", "hyperkalemia"), ("Enalapril", "Ibuprofen", "moderate", "reduced antihypertensive effect and kidney injury"),
    ("Ramipril", "Ibuprofen", "moderate", "reduced antihypertensive effect and kidney injury"), ("Losartan", "Ibuprofen", "moderate", "reduced antihypertensive effect and kidney injury"),
    ("Lisinopril", "Naproxen", "moderate", "reduced antihypertensive effect and kidney injury"), ("Lisinopril", "Diclofenac", "moderate", "reduced antihypertensive effect and kidney injury"),
    ("Lisinopril", "Losartan", "moderate", "hyperkalemia and renal impairment"), ("Lisinopril", "Sulfamethoxazole", "moderate", "hyperkalemia"),
    ("Spironolactone", "Sulfamethoxazole", "moderate", "hyperkalemia"),
    ("Simvastatin", "Clarithromycin", "major", "myopathy and rhabdomyolysis"), ("Simvastatin", "Amiodarone", "major", "myopathy and rhabdomyolysis"),
    ("Simvastatin", "Diltiazem", "moderate", "increased statin exposure"), ("Simvastatin", "Verapamil", "moderate", "increased statin exposure"),
    ("Atorvastatin", "Clarithromycin", "major", "myopathy and rhabdomyolysis"), ("Atorvastatin", "Diltiazem", "moderate", "increased statin exposure"),
    ("Atorvastatin", "Fluconazole", "moderate", "increased statin exposure"), ("Atorvastatin", "Carbamazepine", "moderate", "reduced statin effect"),
    ("Digoxin", "Amiodarone", "major", "digoxin toxicity"), ("Digoxin", "Verapamil", "major", "digoxin toxicity and bradycardia"), ("Digoxin", "Furosemide", "moderate", "hypokalemia raises digoxin toxicity"),
    ("Digoxin", "Spironolactone", "moderate", "altered digoxin levels"), ("Digoxin", "Clarithromycin", "moderate", "digoxin toxicity"),
    ("Digoxin", "Hydrochlorothiazide", "moderate", "hypokalemia raises digoxin toxicity"),
    ("Metoprolol", "Verapamil", "major", "bradycardia and heart block"), ("Metoprolol", "Diltiazem", "major", "bradycardia and heart block"),
    ("Atenolol", "Verapamil", "major", "bradycardia and heart block"), ("Propranolol", "Verapamil", "major", "bradycardia and heart block"),
    ("Carvedilol", "Diltiazem", "moderate", "bradycardia"), ("Metoprolol", "Fluoxetine", "moderate", "increased beta-blocker exposure"),
    ("Insulin Glargine", "Propranolol", "moderate", "masked hypoglycemia symptoms"), ("Insulin Glargine", "Metoprolol", "moderate", "masked hypoglycemia symptoms"),
    ("Glipizide", "Propranolol", "moderate", "masked hypoglycemia symptoms"), ("Amiodarone", "Metoprolol", "moderate", "bradycardia"), ("Amiodarone", "Diltiazem", "moderate", "bradycardia"),
    ("Fluoxetine", "Tramadol", "major", "serotonin syndrome"), ("Citalopram", "Tramadol", "major", "serotonin syndrome"), ("Escitalopram", "Tramadol", "major", "serotonin syndrome"),
    ("Venlafaxine", "Tramadol", "major", "serotonin syndrome"), ("Duloxetine", "Tramadol", "major", "serotonin syndrome"), ("Amitriptyline", "Tramadol", "major", "serotonin syndrome"),
    ("Sertraline", "Amitriptyline", "moderate", "serotonin syndrome risk"), ("Fluoxetine", "Amitriptyline", "moderate", "elevated tricyclic levels"),
    ("Fluoxetine", "Ibuprofen", "moderate", "increased GI bleeding risk"), ("Sertraline", "Ibuprofen", "moderate", "increased GI bleeding risk"),
    ("Citalopram", "Ibuprofen", "moderate", "increased GI bleeding risk"), ("Escitalopram", "Naproxen", "moderate", "increased GI bleeding risk"),
    ("Citalopram", "Amiodarone", "major", "QT prolongation"), ("Escitalopram", "Clarithromycin", "major", "QT prolongation"), ("Quetiapine", "Clarithromycin", "moderate", "QT prolongation"),
    ("Citalopram", "Azithromycin", "moderate", "QT prolongation"), ("Levofloxacin", "Amiodarone", "major", "QT prolongation"), ("Azithromycin", "Amiodarone", "major", "QT prolongation"),
    ("Levofloxacin", "Prednisone", "moderate", "tendon rupture risk"), ("Ciprofloxacin", "Prednisone", "moderate", "tendon rupture risk"),
    ("Prednisone", "Ibuprofen", "moderate", "increased GI bleeding risk"), ("Aspirin", "Prednisone", "moderate", "increased GI ulcer risk"),
    ("Diazepam", "Morphine", "major", "profound sedation and respiratory depression"), ("Lorazepam", "Oxycodone", "major", "profound sedation and respiratory depression"),
    ("Alprazolam", "Hydrocodone", "major", "profound sedation and respiratory depression"), ("Diazepam", "Oxycodone", "major", "profound sedation and respiratory depression"),
    ("Lorazepam", "Morphine", "major", "profound sedation and respiratory depression"), ("Alprazolam", "Tramadol", "major", "profound sedation and respiratory depression"),
    ("Gabapentin", "Morphine", "major", "respiratory depression"), ("Gabapentin", "Oxycodone", "major", "respiratory depression"), ("Gabapentin", "Hydrocodone", "moderate", "respiratory depression"),
    ("Quetiapine", "Lorazepam", "moderate", "additive sedation"), ("Olanzapine", "Diazepam", "moderate", "additive sedation"), ("Codeine", "Diazepam", "major", "profound sedation and respiratory depression"),
    ("Hydrochlorothiazide", "Ibuprofen", "moderate", "reduced diuretic effect"), ("Furosemide", "Naproxen", "moderate", "reduced diuretic effect"),
    ("Glipizide", "Fluconazole", "major", "severe hypoglycemia"), ("Glimepiride", "Fluconazole", "major", "severe hypoglycemia"), ("Glipizide", "Ciprofloxacin", "moderate", "dysglycemia"),
    ("Glimepiride", "Levofloxacin", "moderate", "dysglycemia"), ("Insulin Glargine", "Prednisone", "moderate", "reduced glycemic control"), ("Metformin", "Prednisone", "moderate", "reduced glycemic control"),
    ("Empagliflozin", "Furosemide", "moderate", "volume depletion"), ("Dapagliflozin", "Hydrochlorothiazide", "moderate", "volume depletion"),
    ("Carbamazepine", "Clarithromycin", "major", "carbamazepine toxicity"), ("Carbamazepine", "Fluoxetine", "moderate", "altered carbamazepine levels"),
    ("Levothyroxine", "Omeprazole", "moderate", "reduced levothyroxine absorption"), ("Levothyroxine", "Pantoprazole", "moderate", "reduced levothyroxine absorption"),
    ("Alendronate", "Ibuprofen", "moderate", "increased GI irritation"),
]
orig_i = {frozenset((r["drug_a"], r["drug_b"])) for r in ORIG_INTER}
seen, tmp = set(orig_i), []
for x in NEW_INTER:
    k = frozenset(x[:2])
    assert x[0] in CLASS and x[1] in CLASS, x
    if k not in seen:
        seen.add(k)
        tmp.append(x)
NEW_INTER = rnd.sample(tmp, 89)
inter = ORIG_INTER + [dict(drug_a=a, drug_b=b, severity=s, effect=e) for a, b, s, e in NEW_INTER]
assert len(inter) == 100
MAJOR = {frozenset((r["drug_a"], r["drug_b"])) for r in inter if r["severity"] == "major"}

# ------------------------------------------------------------------ patients
FEMALE = "Maria Aisha Sofia Emma Olivia Yuki Mei Priya Fatima Hana Lucia Elena Grace Nora Amina Chloe Isabel Sana Ingrid Leila Mina Ruth Tara Zoe Diana Kavya Jiwoo Anna Camila Rosa".split()
MALE = "James Robert Liam Noah Ahmed Hiroshi Wei Arjun Omar Minho Carlos Mateo Daniel Samuel Ivan Lars Kofi Tariq Victor Hugo Ethan Marcus Rahul Jin Pedro Leon Felix Andre Sean Dev Tomas".split()
LAST = "Silva Kim Patel Nguyen Garcia Muller Okafor Tanaka Haddad Rossi Kowalski Johansson Ali Park Singh Lopez Moreau Costa Ivanov Chen Santos Brown Walker Reyes Fischer Novak Yilmaz Mbeki Larsen Ortiz Dubois Khan Sato Baker Evans Cruz Romano Hughes Ahmed Lee Bauer Torres Henry Murphy Stone Diaz Cole Young Wright Gray".split()

CHRONIC = {"Hypertension": 14, "Type 2 Diabetes": 10, "Hyperlipidemia": 10, "Asthma": 4, "COPD": 4, "Atrial Fibrillation": 4, "Heart Failure": 3,
           "Coronary Artery Disease": 4, "Myocardial Infarction": 2, "Stroke": 2, "Depression": 6, "Anxiety Disorder": 5, "Bipolar Disorder": 1,
           "Schizophrenia": 1, "Epilepsy": 2, "Migraine": 3, "Hypothyroidism": 4, "Hyperthyroidism": 1, "Osteoarthritis": 5, "Rheumatoid Arthritis": 2,
           "Gout": 3, "Osteoporosis": 3, "GERD": 5, "Insomnia": 3, "Chronic Pain": 3, "Allergic Rhinitis": 3, "Peripheral Neuropathy": 2, "Obesity": 4,
           "Cirrhosis": 1, "Dementia": 1, CKD: 2, "Peptic Ulcer Disease": 2, "Angina": 2, "Benign Prostatic Hyperplasia": 2, "Long QT Syndrome": 1,
           "Pancreatitis": 1, "Intracranial Hemorrhage": 1, "Deep Vein Thrombosis": 2}
ACUTE = {"Pneumonia": ["Azithromycin", "Clarithromycin", "Levofloxacin", "Ceftriaxone", "Cefuroxime", "Amoxicillin", "Doxycycline", "Erythromycin", "Ampicillin"],
         "Urinary Tract Infection": ["Sulfamethoxazole", "Ciprofloxacin", "Cephalexin"], "Influenza": ["Oseltamivir"], "Pharyngitis": ["Penicillin V", "Amoxicillin", "Cephalexin"],
         "Herpes Zoster": ["Acyclovir"], "Candidiasis": ["Fluconazole"], "Acne Vulgaris": ["Doxycycline", "Minocycline"]}
CAND = {"Type 2 Diabetes": ["Metformin", "Glipizide", "Glimepiride", "Empagliflozin", "Dapagliflozin", "Sitagliptin", "Liraglutide", "Semaglutide", "Insulin Glargine", "Insulin Detemir"],
        "Hypertension": ["Lisinopril", "Enalapril", "Ramipril", "Losartan", "Valsartan", "Olmesartan", "Amlodipine", "Hydrochlorothiazide", "Chlorthalidone", "Metoprolol", "Atenolol"],
        "Hyperlipidemia": ["Atorvastatin", "Simvastatin", "Rosuvastatin", "Pravastatin"], "Asthma": ["Albuterol", "Salmeterol", "Montelukast"],
        "COPD": ["Albuterol", "Salmeterol", "Prednisone"], "Atrial Fibrillation": ["Warfarin", "Apixaban", "Rivaroxaban", "Metoprolol", "Diltiazem", "Digoxin", "Amiodarone"],
        "Heart Failure": ["Furosemide", "Bumetanide", "Carvedilol", "Metoprolol", "Spironolactone", "Lisinopril", "Digoxin"],
        "Coronary Artery Disease": ["Aspirin", "Clopidogrel", "Atorvastatin", "Metoprolol", "Ticagrelor"], "Myocardial Infarction": ["Aspirin", "Clopidogrel", "Atorvastatin", "Carvedilol", "Ticagrelor"],
        "Stroke": ["Clopidogrel", "Atorvastatin", "Aspirin", "Apixaban"], "Angina": ["Metoprolol", "Amlodipine", "Aspirin"], "Deep Vein Thrombosis": ["Apixaban", "Rivaroxaban", "Warfarin"],
        "Depression": ["Sertraline", "Fluoxetine", "Citalopram", "Escitalopram", "Venlafaxine", "Duloxetine", "Amitriptyline"],
        "Anxiety Disorder": ["Sertraline", "Escitalopram", "Alprazolam", "Lorazepam", "Diazepam"], "Bipolar Disorder": ["Quetiapine", "Olanzapine", "Carbamazepine"],
        "Schizophrenia": ["Risperidone", "Olanzapine", "Quetiapine"], "Epilepsy": ["Levetiracetam", "Carbamazepine", "Gabapentin"],
        "Migraine": ["Propranolol", "Amitriptyline", "Ibuprofen", "Naproxen"], "Hypothyroidism": ["Levothyroxine"],
        "Osteoarthritis": ["Ibuprofen", "Naproxen", "Celecoxib", "Diclofenac", "Tramadol"], "Rheumatoid Arthritis": ["Prednisone", "Naproxen", "Methylprednisolone", "Dexamethasone"],
        "Gout": ["Naproxen", "Prednisone"], "Osteoporosis": ["Alendronate"], "GERD": ["Omeprazole", "Pantoprazole", "Esomeprazole", "Famotidine"],
        "Peptic Ulcer Disease": ["Omeprazole", "Pantoprazole", "Famotidine"], "Insomnia": ["Lorazepam", "Amitriptyline"],
        "Chronic Pain": ["Gabapentin", "Tramadol", "Morphine", "Oxycodone", "Hydrocodone", "Duloxetine"], "Allergic Rhinitis": ["Cetirizine", "Loratadine", "Montelukast"],
        "Peripheral Neuropathy": ["Gabapentin", "Duloxetine", "Amitriptyline"], "Obesity": ["Semaglutide", "Liraglutide"], "Cirrhosis": ["Spironolactone", "Furosemide"]}
RULE_OUT = ["Asthma", "Type 2 Diabetes", "Heart Failure", "COPD", "Hypothyroidism", "Epilepsy", "Atrial Fibrillation", "Coronary Artery Disease", "Stroke", "Gout", "Dementia", "Depression"]
ALLERGENS = [("Penicillin", "class"), ("Cephalosporin", "class"), ("Sulfonamide", "class"), ("Macrolide", "class"), ("NSAID", "class"), ("Opioid", "class"),
             ("Fluoroquinolone", "class"), ("Tetracycline", "class"), ("Codeine", "drug"), ("Aspirin", "drug"), ("Ibuprofen", "drug"), ("Amoxicillin", "drug"),
             ("Sulfamethoxazole", "drug"), ("Morphine", "drug"), ("Atorvastatin", "drug"), ("Lisinopril", "drug")]
REACT = [("rash", "mild"), ("rash", "moderate"), ("hives", "moderate"), ("nausea", "mild"), ("GI upset", "mild"), ("bronchospasm", "severe"),
         ("angioedema", "severe"), ("anaphylaxis", "severe"), ("myalgia", "mild")]
STOP = ["side effects", "switched to alternative therapy", "no longer indicated", "patient request", "poor tolerance", "dose change"]

keep = lambda name: [r for r in read(name) if r["patient_id"] in BASE]
patients = [r for r in read("patients.csv") if r["id"] in BASE]
conds, meds, allergies, labs = keep("conditions.csv"), keep("medications.csv"), keep("allergies.csv"), keep("labs.csv")
used_names = {r["name"] for r in patients}


def weighted(pool, exclude):
    items = [(k, w) for k, w in pool.items() if k not in exclude]
    return rnd.choices([k for k, _ in items], [w for _, w in items])[0]


def make_labs(pid, active, drugs):
    out, dates_used = [], set()

    def add(test, unit, lo, hi, n, dec):
        ds = sorted(rnd.sample(range(0, 700, 7), n))
        for off in ds:
            d = plus("2024-01-01", off)
            if (test, d) in dates_used:
                continue
            dates_used.add((test, d))
            v = round(rnd.uniform(lo, hi), dec) if dec else int(rnd.uniform(lo, hi))
            out.append({"patient_id": pid, "test": test, "value": f"{v:.{dec}f}" if dec else str(v), "unit": unit, "date": d})

    if "Type 2 Diabetes" in active:
        add("HbA1c", "%", 6.0, 10.5, rnd.randint(2, 3), 1)
        add("Glucose", "mg/dL", 90, 260, 1, 0)
    if CKD in active:
        add("eGFR", "mL/min", 15, 29, 2, 0)
        add("Creatinine", "mg/dL", 2.0, 4.0, 1, 1)
        add("Potassium", "mmol/L", 4.2, 5.6, 1, 1)
    elif {"Heart Failure", "Atrial Fibrillation"} & set(active) or {"Furosemide", "Spironolactone", "Digoxin"} & set(drugs):
        add("Potassium", "mmol/L", 3.6, 5.2, 1, 1)
        add("Sodium", "mmol/L", 132, 144, 1, 0)
    if "Warfarin" in drugs:
        add("INR", "", 1.6, 3.8, 2, 1)
    if "Hyperlipidemia" in active or {"Atorvastatin", "Simvastatin", "Rosuvastatin", "Pravastatin"} & set(drugs):
        add("LDL", "mg/dL", 55, 170, 2, 0)
        add("HDL", "mg/dL", 30, 70, 1, 0)
    if {"Hypothyroidism", "Hyperthyroidism"} & set(active) or "Levothyroxine" in drugs:
        add("TSH", "mIU/L", 0.2, 9.0, 2, 1)
    if "Cirrhosis" in active:
        add("ALT", "U/L", 20, 120, 1, 0)
        add("Platelets", "K/uL", 60, 160, 1, 0)
    if rnd.random() < 0.6:
        add("Hemoglobin", "g/dL", 10, 16.5, 1, 1)
    if not out:
        add("Hemoglobin", "g/dL", 11, 16, 1, 1)
    return out


for i in range(5, 101):
    pid = f"P{i:03d}"
    sex = rnd.choice("MF")
    while True:
        name = f"{rnd.choice(FEMALE if sex == 'F' else MALE)} {rnd.choice(LAST)}"
        if name not in used_names:
            used_names.add(name)
            break
    age = rnd.randint(22, 91)
    patients.append({"id": pid, "name": name, "age": age, "sex": sex})

    # allergies first (so prescribing can avoid them)
    my_allergens, k = [], rnd.choices([0, 1, 2], [15, 55, 30])[0]
    for a, kind in rnd.sample(ALLERGENS, k):
        r, s = rnd.choice(REACT)
        my_allergens.append((a, kind))
        allergies.append({"patient_id": pid, "allergen": a, "kind": kind, "reaction": r, "severity": s})
    allergic = {a for a, _ in my_allergens}

    # conditions
    n_chronic = 1 + (rnd.random() < .45) + (age > 45 and rnd.random() < .6) + (age > 65 and rnd.random() < .6) + (age > 70 and rnd.random() < .4)
    active, status = [], {}
    while len(active) < n_chronic:
        c = weighted(CHRONIC, active)
        if c == "Benign Prostatic Hyperplasia" and sex == "F":
            continue
        if {c, *active} >= {"Hypothyroidism", "Hyperthyroidism"}:
            continue
        active.append(c)
    for c in active:
        status[c] = "resolved" if c in ("Peptic Ulcer Disease", "Deep Vein Thrombosis", "Pancreatitis") and rnd.random() < .6 else "active"
        conds.append({"patient_id": pid, "condition": c, "status": status[c], "date": rdate(f"{2025 - min(age - 18, 25)}-01-01", "2025-06-30"), "ruled_out": "0"})
    live = [c for c in active if status[c] == "active"]
    acute = rnd.sample(list(ACUTE), rnd.choice([0, 0, 1, 1, 2]))
    for c in acute:
        conds.append({"patient_id": pid, "condition": c, "status": "resolved", "date": rdate("2024-01-01", "2025-09-15"), "ruled_out": "0"})
    for c in rnd.sample([x for x in RULE_OUT if x not in active], rnd.choice([0, 1, 1, 2])):
        conds.append({"patient_id": pid, "condition": c, "status": "", "date": rdate("2024-01-01", "2025-09-30"), "ruled_out": "1"})

    # medications
    chosen, classes = [], set()

    def allowed(d):
        return (d not in chosen and CLASS[d] not in classes and d not in allergic and CLASS[d] not in allergic
                and not any((d, c) in CONTRA for c in live) and not any(frozenset((d, o)) in MAJOR for o in chosen))

    def add_med(d, start, end="", reason=""):
        chosen.append(d)
        classes.add(CLASS[d])
        dose, freq = DOSE[d]
        meds.append({"patient_id": pid, "drug": d, "dose": dose, "frequency": freq, "start": start, "end": end, "reason_stopped": reason})

    for c in live:
        for _ in range(2 if c in ("Hypertension", "Type 2 Diabetes", "Heart Failure", "Coronary Artery Disease") and rnd.random() < .4 else 1):
            opts = [d for d in CAND.get(c, []) if allowed(d)]
            if opts and rnd.random() < .85:
                d = rnd.choice(opts)
                start = rdate("2012-01-01", "2025-08-31")
                if rnd.random() < .2:
                    add_med(d, start, plus(start, rnd.randint(90, 900)) if plus(start, 900) < END else END, rnd.choice(STOP))
                else:
                    add_med(d, start)
    for c in acute:
        opts = [d for d in ACUTE[c] if allowed(d)]
        if opts:
            s = next(x["date"] for x in reversed(conds) if x["patient_id"] == pid and x["condition"] == c)
            add_med(rnd.choice(opts), s, plus(s, rnd.randint(5, 14)), "course completed")
    if not chosen:  # make sure everyone has at least one prescription on record
        for d in rnd.sample(sorted(CLASS), len(CLASS)):
            if allowed(d) and d in sum(CAND.values(), []):
                add_med(d, rdate("2018-01-01", "2025-06-30"))
                break
    # lab dates drawn independently of medication timing; labs reflect currently-taken drugs
    labs += make_labs(pid, live, [m["drug"] for m in meds if m["patient_id"] == pid and not m["end"]])

by_id = lambda rows, key: sorted(rows, key=lambda r: (r[key], ))
write("patients.csv", ["id", "name", "age", "sex"], sorted(patients, key=lambda r: r["id"]))
write("conditions.csv", ["patient_id", "condition", "status", "date", "ruled_out"], by_id(conds, "patient_id"))
write("medications.csv", ["patient_id", "drug", "dose", "frequency", "start", "end", "reason_stopped"], by_id(meds, "patient_id"))
write("allergies.csv", ["patient_id", "allergen", "kind", "reaction", "severity"], by_id(allergies, "patient_id"))
write("labs.csv", ["patient_id", "test", "value", "unit", "date"], by_id(labs, "patient_id"))
write("drugs.csv", ["name", "class"], [{"name": d, "class": c} for d, c in CLASS.items()])
write("contraindications.csv", ["drug", "condition", "severity", "reason"], contra)
write("interactions.csv", ["drug_a", "drug_b", "severity", "effect"], inter)
for n in ("patients", "conditions", "medications", "allergies", "labs", "drugs", "contraindications", "interactions"):
    print(f"{n:18}{len(read(n + '.csv')):>5} rows")

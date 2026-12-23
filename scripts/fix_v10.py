import pathlib
p = pathlib.Path("reports/final_submission_fr/MedRestore_Gen_Rapport_Final_FR_v10.tex")
tex = p.read_text(encoding="utf-8", errors="ignore")

def rep(old, new, label):
    global tex
    if old in tex:
        tex = tex.replace(old, new)
        print("OK", label)
    else:
        print("MISS", label)

# 1. Remove standalone Annex F intro block (from \section* to before \chapter{Résultats...)
import re
pattern = re.compile(r"\\section\*\{Introduction et protocole d'évaluation \(Annexe F\)\}.*?\\chapter\{Résultats du sprint expérimental de décembre 2026\}", re.S)
m = pattern.search(tex)
if m:
    tex = pattern.sub(r"\\chapter{Résultats du sprint expérimental de décembre 2026}", tex)
    print("OK removed standalone block")
else:
    print("MISS standalone block")

# 2. Integrate into F.1: prepend paragraphs before "Ce chapitre présente..."
old_f1_start = "Ce chapitre présente les résultats réellement calculés pendant le sprint."
intro = ("Cette annexe présente un sprint exploratoire utilisant des reconstructions TCIA réelles à faible dose, "
"appariées à des références pleine dose. Cette évaluation ne s'applique pas au protocole principal de validation "
"unifiée décrit dans les chapitres 1 à 6. Les métriques de l'annexe F ne sont pas comparées directement à celles "
"du protocole principal.\n\n"
"La partition fold-1 est distincte de la partition principale 39/5/5 : entraînement 33 patients, validation "
"5 patients, test 11 patients. Les patients de validation fold-1 sont <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID> "
"(50 tranches au total, 10 par patient). Les patients de test fold-1 utilisés pour ce sprint sont "
"<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID> (50 tranches par patient, 250 tranches au total, soit un sous-ensemble "
"de cinq des onze patients de la partition fold-1 ; les six autres patients de test fold-1 ne sont pas "
"représentés dans les résultats rapportés ici, faute de justification documentée dans les manifestes du sprint). "
"Les comptages sont confirmés par les fichiers \\texttt{fold1\\_val\\_per\\_patient.csv} et "
"\\texttt{fold1\\_test\\_per\\_patient.csv} (dossier \\texttt{stage3d\\_fold1/}).\n\n")
if old_f1_start in tex and "sous-ensemble de cinq des onze" not in tex:
    tex = tex.replace(old_f1_start, intro + old_f1_start, 1)
    print("OK integrated F.1")
else:
    print("MISS/ALREADY F.1", old_f1_start in tex)

# 3. NPS correction (exact sentence in F.4)
old_nps = "La basse dose présente une puissance élevée en haute fréquence, conformément à un bruit de type Poisson dans le domaine des projections."
new_nps = ("La puissance spectrale plus élevée observée aux hautes fréquences dans les images basse dose "
"traduit une modification du contenu fréquentiel du bruit. Cette observation ne permet toutefois pas, "
"à elle seule, d'identifier une distribution de Poisson ni de déterminer précisément le mécanisme de bruit de reconstruction.")
rep(old_nps, new_nps, "NPS Poisson sentence")

old_nps2 = "Cette observation est cohérente avec l'hypothèse B50f : la restauration par régression lisse le bruit fin, ce qui améliore les métriques d'intensité mais peut altérer la texture fine."
new_nps2 = ("L'hypothèse d'une influence du noyau de reconstruction B50f sur la texture haute fréquence reste non testée "
"et doit être considérée comme une piste d'interprétation, et non comme une conclusion démontrée.")
rep(old_nps2, new_nps2, "NPS B50f sentence")

# 4. Abstract punctuation + TCIA phrase
old_abs = "Note : l'annexe F présente une évaluation complémentaire post-gel sur des reconstructions TCIA réelle faible dose, sous partition fold-1 distincte ; ses métriques ne sont pas comparées directement à celles du protocole principal (simulé). :"
new_abs = "L'annexe F présente une évaluation complémentaire post-gel sur des reconstructions TCIA réelles à faible dose, appariées à des références pleine dose, sous partition fold-1 distincte ; ses métriques ne sont pas comparées directement à celles du protocole principal (simulé)."
rep(old_abs, new_abs, "abstract")

# fix "les résultats montrent :" duplicated colon handled; ensure clean transition
rep("les résultats montrent :\n\nL'annexe F", "les résultats montrent :\n\nL'annexe F", "abstract transition check (no-op if present)")

# 5. Global TCIA phrase variants -> required wording
rep("reconstructions TCIA réel faible dose appariées", "reconstructions TCIA réelles à faible dose, appariées à des références pleine dose", "TCIA variant A")
rep("reconstructions TCIA réelle faible dose appariées avec des références pleine dose", "reconstructions TCIA réelles à faible dose, appariées à des références pleine dose", "TCIA variant B")
rep("des acquisitions TCIA réelle faible dose appariées avec des références pleine dose", "des reconstructions TCIA réelles à faible dose, appariées à des références pleine dose", "TCIA variant C")
rep("reconstructions TCIA réelle faible dose", "reconstructions TCIA réelles à faible dose", "TCIA variant D")
# avoid double "à des références pleine dose, appariées à des références pleine dose" - fix artefact
tex = tex.replace("appariées à des références pleine dose, appariées à des références pleine dose", "appariées à des références pleine dose")
tex = tex.replace("appariées avec des références pleine dose", "appariées à des références pleine dose")

# Ensure seqsplit / allow break for long path in F.1: already shortened.

p.write_text(tex, encoding="utf-8")
print("saved")
print("Validation: 50 slices present:", "Validation: 50 slices" in tex)
print("English Test: present:", "Test: 50 slices per patient" in tex)
print("subset phrase:", "sous-ensemble de cinq des onze" in tex)
print("old Poisson causal:", "conformément à un bruit de type Poisson" in tex)
print("new NPS Poisson gate:", "ne permet toutefois pas, à elle seule, d'identifier une distribution de Poisson" in tex)
print("B50f gate:", "reste non testée et doit être considérée comme une piste" in tex)
print("old TCIA réelle faible:", "TCIA réelle faible dose" in tex)
print("standalone intro present:", "Introduction et protocole d'évaluation" in tex)

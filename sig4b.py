import re
from decimal import Decimal, ROUND_HALF_UP

p = r"reports/final_submission_fr/MedRestore_Gen_Rapport_Final_FR_v4.tex"
s = open(p, encoding="utf-8").read()

def round_sig4_brace(m):
    whole = m.group(1)
    frac = m.group(2)
    d = Decimal(whole + "." + frac)
    if d == 0:
        return "0{,}0000"
    magnitude = d.adjusted()
    places = 3 - magnitude
    q = Decimal(1).scaleb(-places)
    r = d.quantize(q, rounding=ROUND_HALF_UP)
    out = format(r, "f")
    if "." in out:
        a, b = out.split(".")
        return a + "{,}" + b
    else:
        return out + "{,}0000"

pattern = re.compile(r"(\d+)\{,\}(\d+)")
new = pattern.sub(round_sig4_brace, s)

# Clarify K=5 standard deviation using verified source.
old_std = r"Pour cinq tirages initiaux de bruit sous protocole gelé, l'écart-type agrégé corrigé ($\mathrm{ddof}=1$) de la métrique principale de restauration atteint $0{,}0224386204$. Cette grandeur caractérise la dispersion intrinsèque due au germe stochastique initial $z_T$ sous DDIM et ne constitue pas une estimation d'incertitude prédictive calibrée."
new_std = r"Pour cinq tirages initiaux de bruit sous protocole gelé, l'écart-type agrégé corrigé ($\mathrm{ddof}=1$) atteint $0{,}02244$ pour le Modèle~C ($\lambda=0{,}05$) sur les $100$ coupes de test. Cette valeur est la moyenne, sur ces $100$ coupes, des écarts-types pixel par pixel entre cinq réplicats DDIM ($\eta=0$, $50$ pas), exprimée en unités normalisées. Elle caractérise la dispersion stochastique due au germe initial $z_T$ et ne constitue pas une incertitude prédictive calibrée."
assert old_std in new, "std text not found"
new = new.replace(old_std, new_std)

open(p, "w", encoding="utf-8").write(new)
print("done")

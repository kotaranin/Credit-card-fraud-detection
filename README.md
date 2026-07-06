# Primena neuronskih mreža za predviđanje prevara u finansijama

## 1. Opis problema

Detekcija prevara pri korišćenju kreditnih kartica spada u oblast **binarne klasifikacije** - za svaku transakciju potrebno je odrediti da li je legitimna (klasa 0) ili prevarantska (klasa 1).

Centralni izazov ovog problema je ekstremna **neuravnoteženost klasa**: svega ~0,17% transakcija su prevare. Model koji bi uvek predviđao legitimnu transakciju postigao bi tačnost od ~99,8%, ali ne bi detektovao nijednu prevaru. Zbog toga su primenjene posebne tehnike za rad sa neuravnoteženim skupovima podataka, a umesto tačnosti korišćene su prikladnije metrike evaluacije.

---

## 2. Podaci

### Izvor

Skup podataka preuzet je sa platforme [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Sadrži transakcije korisnika kreditnih kartica iz septembra 2013. godine.

### Struktura

| Kolona | Opis |
|--------|------|
| V1–V28 | PCA transformisane numeričke karakteristike (anonimizirane) |
| Amount | Iznos transakcije u eurima |
| Time | Sekunde od prve transakcije u skupu (izbačeno) |
| Class | Ciljna promenljiva: 0 = legitimna, 1 = prevara |

Ukupno: **284 807** transakcija, od kojih su svega **492 prevare** (~0,17%).

### Analiza i preprocesiranje

**Istraživačka analiza:**
- Skup podataka je kompletan - nema nedostajućih vrednosti.
- Vizuelizacija raspodele klasa potvrđuje ekstremnu neuravnoteženost.
- Analiza kolone `Amount` pokazuje statistički uočljivu razliku između klasa: prosečni iznos prevarantskih transakcija (~122 evra) veći je od prosečnog iznosa legitimnih (~88 evra), sa izraženijim repom distribucije kod prevara.
- Kolone V1–V28 nisu interpretirane jer su anonimizovane PCA transformacijom.

**Preprocesiranje:**
- Kolona `Time` izbačena jer ne nosi semantičku informaciju korisnu za model.
- Podaci podeljeni na trening (64%), validacioni (16%) i test skup (20%), uz `stratify` parametar koji čuva proporciju klasa u svakom skupu.
- Primenjena standardizacija (`StandardScaler`) isključivo na osnovu trening skupa.
- Podaci konvertovani u PyTorch tenzore i učitavani putem `DataLoader`-a sa veličinom batch-a 256.
- Primenjen `WeightedRandomSampler` koji dodeljuje veću verovatnoću uzorkovanja prevarantskim transakcijama, osiguravajući reprezentativan broj obe klase u svakom batch-u.

---

## 3. Arhitektura modela

Korišćena je **feedforward neuronska mreža (MLP)** implementirana u PyTorch-u.

```
Ulaz: 29 karakteristika (V1–V28 + Amount)
         ↓
  Linear(29 → 128) → BatchNorm → ReLU → Dropout(0.3)
         ↓
  Linear(128 → 64) → BatchNorm → ReLU → Dropout(0.3)
         ↓
  Linear(64 → 32)  → BatchNorm → ReLU → Dropout(0.3)
         ↓
  Linear(32 → 1)   → Sigmoid
         ↓
Izlaz: verovatnoća [0, 1]
```

Mreža se sužava (29 -> 128 -> 64 -> 32 -> 1), pri čemu svaki sloj uči sve apstraktnije obrasce. **Batch normalizacija** stabilizuje trening, a **Dropout** (stopa 0,3) sprečava overfitting nasumičnim isključivanjem 30% neurona tokom treninga.

---

## 4. Trening

**Funkcija gubitka:** `BCELoss` (Binary Cross-Entropy)

**Optimizator:** Adam (lr=0,001, weight_decay=1e-5)

**Early stopping:** trening se prekida ako validacioni gubitak ne opadne tokom 7 uzastopnih epoha (`patience=7`), a učitava se model sa najboljim validacionim gubitkom.

Trening je zaustavljen u **30. epohi**. Model stabilno konvergira - u početnim epohama gubitak naglo opada, a nakon toga prelazi u fazu finog podešavanja sa minimalnim oscilacijama, što potvrđuje uspešnu generalizaciju.

---

## 5. Analiza osetljivosti i hiperparametarska optimizacija

Eksperimentisano je sa **pragom odlučivanja** - granicom verovatnoće iznad koje se transakcija klasifikuje kao prevara.

| Prag | Precision | Recall | F1-score | Propuštene prevare |
|------|-----------|--------|----------|--------------------|
| 0,50 | 0,5283 | 0,8571 | 0,6537 | 14 |
| 0,60 | 0,5455 | 0,8571 | 0,6667 | 14 |
| 0,70 | 0,5646 | 0,8469 | 0,6776 | 15 |
| 0,80 | 0,5857 | 0,8367 | 0,6891 | 16 |
| 0,90 | 0,6613 | 0,8367 | 0,7387 | 16 |
| 0,95 | 0,7257 | 0,8367 | 0,7773 | 16 |

Povećanjem praga Precision raste, a Recall blago pada. Razlika između praga 0,5 i 0,95 iznosi svega 2 dodatno propuštene prevare, ali Precision raste za skoro 20%. F1-score je matematički najbolji na pragu 0,95, dok je u praksi prag 0,5 ili 0,6 preporučljiviji jer minimizuje broj propuštenih prevara.

---

## 6. Rezultati evaluacije

Evaluacija je izvršena na test skupu (20% podataka) pri pragu odlučivanja 0,5.

| Metrika | Vrednost |
|---------|----------|
| Accuracy | ~100% |
| Precision | 0,53 |
| Recall | 0,86 |
| F1-score | 0,65 |
| AUC-ROC | 0,98 |
| AUC-PR | 0,80 |

**Matrica konfuzije:**
- Model je ispravno klasifikovao gotovo sve legitimne transakcije.
- Od 98 prevara u test skupu, detektovao je 84 (propustio 14).

---

## 7. Diskusija

**Accuracy** od ~100% je lažna slika koja direktno proizlazi iz ogromnog broja legitimnih transakcija i može se zanemariti.

**Recall** od 86% je ključni rezultat - model pronalazi 86 od 100 prevara, što je primarni cilj u domenu detekcije finansijskih prevara.

**Precision** od 53% je cena visokog Recall-a. Model je u određenoj meri "paranoičan" - banka bi morala da proverava otprilike duplo više transakcija nego što je stvarno prevarantskih. Ovo je prihvatljiv kompromis s obzirom na to da je propuštena prevara finansijski skuplja od lažne uzbune.

**AUC-ROC od 0,98** potvrđuje odličnu sposobnost modela da razdvoji dve klase - kriva skače skoro vertikalno u gornji levi ugao već pri niskom FPR-u.

**AUC-PR od 0,80** je izuzetno dobar rezultat za ovako neuravnotežen dataset. Kriva ostaje na visokoj preciznosti (~0,9) sve do Recall ~0,85, nakon čega naglo opada.

Kombinacija `WeightedRandomSampler` i `BCELoss` pokazala se kao dobar izbor - prethodna verzija koja je koristila i `pos_weight` u funkciji gubitka rezultirala je prevelikom osetljivošću modela i lošim Precision-om.

---

## 8. Zaključak

Primenjena feedforward neuronska mreža postigla je izuzetne rezultate u detekciji prevara pri korišćenju kreditnih kartica. Model sa AUC-ROC od 0,98 i Recall-om od 86% na pragu 0,50 uspešno detektuje veliku većinu prevara uz prihvatljiv broj lažnih uzbuna.

Ključni zaključci:
- Sama tačnost (*accuracy*) nije relevantna metrika za neuravnotežene skupove podataka.
- `WeightedRandomSampler` je efikasna tehnika za rešavanje neuravnoteženosti klasa.
- Prag odlučivanja je važan hiperparametar koji se bira u skladu sa poslovnim prioritetima — niži prag minimizuje propuštene prevare, viši prag minimizuje lažne uzbune.
- Early stopping i Dropout su se pokazali kao efikasne tehnike regularizacije koje sprečavaju overfitting.
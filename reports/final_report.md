# Automatsko prepoznavanje govora pomocu Wav2Vec 2.0 modela

## Apstrakt

Ovaj rad razmatra automatsko prepoznavanje govora za srpski jezik koriscenjem Wav2Vec 2.0 arhitekture. Cilj rada je da se objasni arhitektura modela, evaluira postojeci ASR model na Common Voice Corpus 19.0 Serbian podacima, analizira tip gresaka i zatim sprovede adaptacija modela na srpski jezik uz izuzimanje unapred odabranih test govornika. Rezultati WER i CER metrika popunjavaju se nakon izvrsavanja prilozenog koda.

**Kljucne reci:** automatsko prepoznavanje govora, Wav2Vec 2.0, CTC, Common Voice, srpski jezik, fine-tuning.

## 1. Uvod

Automatsko prepoznavanje govora (ASR) predstavlja zadatak preslikavanja audio signala govora u tekstualnu transkripciju. Problem je znacajan jer omogucava govorne interfejse, automatsko titlovanje, pretragu audio arhiva, asistivne tehnologije i brzu transkripciju govornog sadrzaja.

Za jezike sa manje oznacenih podataka, ukljucujuci srpski, kljucni izazov je nedostatak velikih anotiranih korpusa. Wav2Vec 2.0 pristup taj problem umanjuje self-supervised pretreningom nad neoznacenim govorom, a zatim supervised fine-tuning-om nad manjim skupom transkribovanih snimaka.

## 2. Metode i materijali

### 2.1 Wav2Vec 2.0 arhitektura

Wav2Vec 2.0 obradjuje sirov audio signal. Arhitektura sadrzi tri glavna dela:

1. **Feature encoder**: konvoluciona mreza transformise sirov signal `X` u niz latentnih reprezentacija `Z`.
2. **Transformer context network**: maskirane latentne reprezentacije se obradjuju Transformer encoder-om koji proizvodi kontekstualne reprezentacije `C`.
3. **Quantization module**: latentne reprezentacije se diskretizuju u kvantizovane ciljeve `Q`, koji se koriste u pretraining kontrastivnom zadatku.

Formalno, feature encoder daje:

```text
z_1, ..., z_T = f(X)
```

Transformer mreza daje:

```text
c_1, ..., c_T = g(mask(z_1, ..., z_T))
```

### 2.2 Self-supervised pretraining

U pretraining fazi deo latentnih reprezentacija se maskira. Model za maskirane pozicije mora da izabere tacnu kvantizovanu reprezentaciju medju skupom negativnih primera. Za poziciju `t` kontrastivni gubitak je:

```text
L_m = -log exp(sim(c_t, q_t) / kappa) /
      sum_{q' in Q_t} exp(sim(c_t, q') / kappa)
```

Ovde je `c_t` kontekstualna reprezentacija, `q_t` tacna kvantizovana reprezentacija, `Q_t` skup tacnog i negativnih kandidata, `sim` kosinusna slicnost, a `kappa` temperatura.

Diversity loss podstice upotrebu razlicitih kodova u kvantizacionom codebook-u:

```text
L_d = (1 / (G * V)) * sum_{g=1}^{G} sum_{v=1}^{V} p_{g,v} log p_{g,v}
```

Ukupna funkcija cilja u pretraining-u kombinuje kontrastivni i diversity gubitak:

```text
L = L_m + alpha L_d
```

### 2.3 Fine-tuning za ASR i CTC

Za prepoznavanje govora koristi se `Wav2Vec2ForCTC`. Na Transformer reprezentacije dodaje se linearni izlazni sloj koji proizvodi verovatnoce nad vokabularom. CTC loss se koristi zato sto poravnanje izmedju audio frejmova i tekstualnih tokena nije unapred poznato.

CTC racuna zbir verovatnoca svih validnih poravnanja `pi` koja se svode na ciljnu transkripciju `y`:

```text
P(y | x) = sum_{pi in B^{-1}(y)} P(pi | x)
L_CTC = -log P(y | x)
```

Operator `B` uklanja ponovljene simbole i blank tokene.

### 2.4 Podaci

Koristi se Common Voice Corpus 19.0 za srpski jezik, konfiguracija `sr` u Hugging Face datasetu `mozilla-foundation/common_voice_19_0`. Audio se resampluje na 16 kHz.

Za test skup bira se 30 govornika: 15 muskih i 15 zenskih, ukoliko su metapodaci dovoljno pouzdani. Ako metapodaci nisu potpuni, lista govornika se rucno dogovara sa kolegama koji rade Whisper i Wav2Vec2-BERT varijante.

### 2.5 Eksperimentalni postupak

Postupak je:

1. evaluacija baznog modela nad srpskim Common Voice snimcima,
2. analiza gresaka poredjenjem predikcija i referentnih transkripcija,
3. izbor 30 test govornika,
4. adaptacija modela nad podacima iz kojih su izuzeti test govornici,
5. evaluacija adaptiranog modela na izabranih 30 govornika,
6. poredjenje WER i CER metrika.

## 3. Rezultati i diskusija

Rezultati se ne navode pre stvarnog izvrsavanja koda. Nakon pokretanja pipeline-a, vrednosti iz `results/metrics_baseline.json` i `results/metrics_adapted_test30.json` unose se u tabelu.

| Model | Test skup | WER | CER | Broj iskaza |
|---|---:|---:|---:|---:|
| Bazni Wav2Vec2/MMS model | Svi dostupni test snimci | TODO | TODO | TODO |
| Bazni Wav2Vec2/MMS model | 30 izabranih govornika | TODO | TODO | TODO |
| Adaptirani model | 30 izabranih govornika | TODO | TODO | TODO |

Analiza gresaka se dobija iz:

```text
results/error_analysis_baseline.csv
results/error_summary_baseline.csv
results/error_analysis_adapted_test30.csv
results/error_summary_adapted_test30.csv
```

Ocekivane kategorije gresaka su:

- zamene reci,
- izostavljanja,
- umetanja,
- dijakritici,
- interpunkcija i normalizacija,
- brojevi,
- strana imena i pozajmljenice.

Diskusija treba da uporedi da li adaptacija smanjuje WER/CER i koje greske ostaju dominantne. Posebno je vazno proveriti da li adaptacija poboljsava prepoznavanje srpskih dijakritika i cestih morfoloskih oblika.

## 4. Zakljucak

Wav2Vec 2.0 je pogodan za ASR nad jezicima sa ogranicenim oznacenim podacima jer koristi self-supervised pretraining nad govorom i CTC fine-tuning za transkripciju. U ovom projektu pripremljen je reproduktibilan pipeline za evaluaciju, izbor govornika, adaptaciju i analizu gresaka na Common Voice 19.0 Serbian korpusu.

Konacni zakljucci o performansama treba da se zasnivaju na stvarno izmerenim WER i CER vrednostima nakon izvrsavanja koda u Google Colab okruzenju.

## Literatura

1. Baevski, A., Zhou, H., Mohamed, A. & Auli, M. (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*. arXiv:2006.11477.
2. Hugging Face. *Wav2Vec2 model documentation*. https://huggingface.co/docs/transformers/en/model_doc/wav2vec2
3. Mozilla Common Voice. *Common Voice Corpus 19.0*. https://commonvoice.mozilla.org/


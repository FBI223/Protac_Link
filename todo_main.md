STAN PO ABLACJI `full` (split target, 3 ziarna) I POPRAWKACH EWALUACJI

Zrobione:
- Tryby oceny AUTO (główny), PRED i ORACLE; AUTO top5; exact na linkerach nowych (spoza train); baseline'y bez podpowiedzi (baseline_nn, baseline_freq_auto); przeciek test -> train po podobieństwie warheadów (analysis/honest_eval.py, ablacja i prepare_finetune_data).
- Dropout tokenów naprawiony: token_dropout_all (wszystkie tokeny neutralne naraz) + token_dropout (osobno). Poprzednio wejście bez wskazówek trafiało się w ok. 0,1% przykładów.
- Tokeny [E3_x] i [TGT_x] wyłączone (config: finetune_conditioning), augmentacja SMILES wyłączona (zostaje wariant `augment` w ablacji do porównania).
- Z poniższej listy zrobione: SA/PAINS, [SPAN_n], ocena AUTO, 3 ziarna, augmentacja (i decyzja o jej wyłączeniu), uproszczenie projektu (E3/TGT).

Do zrobienia, w tej kolejności:
1. `python -m protac_link.data.prepare_finetune_data`, potem ablacja z nowym RUN_TAG (np. "v2"). Sprawdzić: czy `AUTO exact` i `AUTO top5` biją `baseline_nn`; czy `AUTO exact na nowych` jest > 0; ile daje dropout (`no_dropout` vs baza).
2. Przeciek: ok. 15% testu ma warhead z Tanimoto >= 0,7 w train. Jeśli to przeszkadza, zmienić split na `warhead_scaffold` albo grupowanie po podobieństwie (cel + warhead), albo raportować wynik na podzbiorze testu o niskim podobieństwie.
3. Dane: patenty (PROTAC_PATENTDB) ZROBIONE (`data.patents`, tylko train, po splicie na bazach; +22,5 tys. wierszy, val i test bez zmian). SPRAWDZONE: patenty pogarszają AUTO (exact -1,4 pp, top-5 -2,2 pp; 2 ziarna, te same val/test) i poprawiają tylko ORACLE (+3,9 pp exact), więc domyślnie WYŁĄCZONE (`data.patents.enabled: false`). Możliwy kompromis do sprawdzenia: mniej patentów (np. `max_per_pair` 1-2) albo ważenie.
4. Dominacja kilku linkerów w train: ograniczyć liczbę wystąpień albo ważyć próbki.
5. Klasyfikator podpowiedzi jest słaby (długość ±1 29%, typ 52%, rozpiętość ±1 31%); poprawić albo użyć retrieval (linkery z podobnych warheadów jako wskazówka).
6. Rygor statystyczny: 5 ziaren, korekta Holma, strojenie LR dla scratch (1e-4, 6e-4), sprawdzenie STOP_RULE="fixed".

Co z literatury warto wziąć

Dynamiczna augmentacja SMILES w fine-tuningu. Link-INVENT losuje zapis SMILES tych samych par w każdej epoce, więc model widzi inny zapis tej samej cząsteczki. U nas fine-tuning ma ok. 25 tys. przykładów i tylko dropout tokenów. To najtańsza poprawa na mało danych. Pretraining ma teraz 1 stały losowy wariant na cząsteczkę.


Metryki z DeLinker i Link-INVENT. Standard to ważność, unikalność, nowość, odtworzenie linkera oraz filtry 2D (SA score, PAINS). Mamy cztery pierwsze. Brakuje SA score i prostych właściwości linkera (udział wiązań rotowalnych, donory wodoru). To kilka linii w generation.py i lepsza ocena jakości chemicznej niż samo exact.


Długość linkera jako liczba wiązań między punktami przyłączenia. Link-INVENT kontroluje "effective length" (wiązania między atomami przyłączenia) i stosunek długości do rozgałęzienia. Nasze [L_n] to liczba ciężkich atomów, która nie odróżnia linkera prostego od rozgałęzionego, a to właśnie dystans decyduje o kompleksie trójskładnikowym. Warto dodać [SPAN_n] albo go zamiast [L_n] przetestować w ablacji.


Główny split. Prace używają splitu po rusztowaniach albo po cząsteczce (Link-INVENT trzymał 287 rusztowań Bemisa-Murcko w walidacji, Nori usuwał te same PROTAC-i ze zbiorów). Mamy target i warhead_scaffold. Zalecam: target jako główny, a warhead_scaffold jako drugi przebieg do porównania.


Pretraining na ChEMBL daje ograniczoną wiedzę o PROTAC-ach. Przegląd pokazuje, że PROTAC-i i małe cząsteczki leżą w prawie rozłącznych obszarach przestrzeni chemicznej (MW 750–1000 Da, ok. 15–20 wiązań rotowalnych). Ablacja pretrained vs scratch testuje dokładnie to, więc zostaw ją jako kluczową. Mamy też znaną lukę typów linkera: ALKYL i PEG są w pretrainingu niedoreprezentowane. Nadpróbkowanie ich w data_prep byłoby uzasadnione.


---


Poniżej zebrałem pomysły z tego, co pokazały wyniki. Kolejność to moja ocena stosunku zysku do pracy.

Warto zrobić (tanie, z dużym sensem)
Doliczyć ziarna 1 i 2 w ablacji (SEEDS = [0, 1, 2]). Bez tego nie wiemy, czy [E3_x], [TGT_x], dropout i augmentacja mają jakikolwiek efekt. To rozstrzygnie, co można usunąć z projektu.
Dopisać do ablacji ocenę na wejściach z AUTO. Dziś dropout tokenów wygląda na szkodliwy tylko dlatego, że test zawsze podaje pełne tokeny. Z tą oceną ablacja będzie uczciwa.
Filtrować wyniki przy generowaniu. Model trafia długość i rozpiętość w ok. 92%. Generuj np. 20 kandydatów i zostaw te zgodne z [L_n]/[SPAN_n], bez PAINS i z niskim SA. To prawie darmowa poprawa jakości bez ponownego treningu.
Test na nowym CDK (ten, który zacząłem). To jedyna ocena, która mierzy Twój realny cel (nowe białko), a nie odtwarzanie znanych linkerów.
Warto rozważyć (więcej pracy)
Poprawić jakość danych pretreningu: cięcie bliższe chemii PROTAC-ów zamiast losowych fragmentów cząsteczki. Najlepszy kandydat na poprawę samego modelu. Wymaga nowego pretreningu.
Więcej danych PROTAC. W DATASETS/ leży folder PROTAC_PATENTDB, który nie jest użyty w config.yaml. Nie sprawdzałem, czy da się go wczytać, ale dane z patentów mogłyby zwiększyć zbiór fine-tuningu.
Uprościć projekt. Jeśli trzy ziarna potwierdzą, że [E3_x] i [TGT_x] nic nie dają, usuń je (mniej kodu, prostsze wejście).
Ograniczenia, o których warto pamiętać
Test split target jest wąski: NUCLEAR i BCL2 prawie nie występują w val i teście, więc nie wiemy, jak model radzi sobie z tymi klasami.
Linkery dłuższe niż ok. 20 atomów model generuje słabo (rzadkie w danych). Poprawa wymagałaby wag dla długich linkerów w pretreningu.
Metryki są chemiczne, nie biologiczne. Nie ma oceny tworzenia kompleksu trójskładnikowego ani dockingu. To osobny, duży temat.

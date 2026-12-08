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

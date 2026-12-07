Co z literatury warto wziąć

Dynamiczna augmentacja SMILES w fine-tuningu. Link-INVENT losuje zapis SMILES tych samych par w każdej epoce, więc model widzi inny zapis tej samej cząsteczki. U nas fine-tuning ma ok. 25 tys. przykładów i tylko dropout tokenów. To najtańsza poprawa na mało danych. Pretraining ma teraz 1 stały losowy wariant na cząsteczkę.


Metryki z DeLinker i Link-INVENT. Standard to ważność, unikalność, nowość, odtworzenie linkera oraz filtry 2D (SA score, PAINS). Mamy cztery pierwsze. Brakuje SA score i prostych właściwości linkera (udział wiązań rotowalnych, donory wodoru). To kilka linii w generation.py i lepsza ocena jakości chemicznej niż samo exact.


Długość linkera jako liczba wiązań między punktami przyłączenia. Link-INVENT kontroluje "effective length" (wiązania między atomami przyłączenia) i stosunek długości do rozgałęzienia. Nasze [L_n] to liczba ciężkich atomów, która nie odróżnia linkera prostego od rozgałęzionego, a to właśnie dystans decyduje o kompleksie trójskładnikowym. Warto dodać [SPAN_n] albo go zamiast [L_n] przetestować w ablacji.


Główny split. Prace używają splitu po rusztowaniach albo po cząsteczce (Link-INVENT trzymał 287 rusztowań Bemisa-Murcko w walidacji, Nori usuwał te same PROTAC-i ze zbiorów). Mamy target i warhead_scaffold. Zalecam: target jako główny, a warhead_scaffold jako drugi przebieg do porównania.


Pretraining na ChEMBL daje ograniczoną wiedzę o PROTAC-ach. Przegląd pokazuje, że PROTAC-i i małe cząsteczki leżą w prawie rozłącznych obszarach przestrzeni chemicznej (MW 750–1000 Da, ok. 15–20 wiązań rotowalnych). Ablacja pretrained vs scratch testuje dokładnie to, więc zostaw ją jako kluczową. Mamy też znaną lukę typów linkera: ALKYL i PEG są w pretrainingu niedoreprezentowane. Nadpróbkowanie ich w data_prep byłoby uzasadnione.
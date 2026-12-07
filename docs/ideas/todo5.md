Można to jednak genialnie zasymulować za pomocą warunkowania tokenami (Token Conditioning).

1. Jak kodować 3D w tokenach i skąd brać dane?
W PROTAC-ach najważniejszym parametrem 3D nie jest kształt samego łącznika, ale dystans w przestrzeni między Głowicą (Target) a Ligazą E3, gdy cząsteczka zwinie się w optymalnej konformacji.

Skąd brać dane: Z RDKit. W data_prep.py, przed pocięciem cząsteczki, generujesz jej trójwymiarową konformację algorytmem ETKDG (AllChem.EmbedMolecule(mol)). RDKit oblicza optymalne współrzędne 3D w ułamku sekundy. Następnie mierzysz odległość w Angstremach (Å) między dwoma atomami, na których dokonałeś cięcia.

Jak to zakodować: Zamiast podawać modelowi tylko [L_10] (łącznik na 10 atomów), podajesz zdykretyzowany dystans 3D: [L_10] [DIST_12-14A].

Efekt: Model uczy się, że aby połączyć dwie głowice oddalone w przestrzeni o 13 Angstremów łącznikiem o długości 10 atomów, musi użyć sztywnego motywu (np. alkinów lub pierścieni triazolowych), a nie wiotkiego łańcucha PEG, który by się zwinął.

2. Jak dodawać kieszenie białkowe (Target i E3)?
Obecnie Twój model łączy dwa ligandy "w próżni". Prawdziwy PROTAC tworzy kompleks potrójny (Ternary Complex) i musi pasować do powierzchni obu białek, żeby nie dochodziło do zawad przestrzennych (steric clashes).

W modelach językowych rozwiązuje się to na dwa proste sposoby:

Tokeny identyfikatorów (Najprostsze): Zamiast samego [L_15] <Głowica> <SEP> <Ligaza>, dajesz modelowi kontekst: [TGT_Kinase] [E3_CRBN] [L_15] <Głowica> <SEP> <Ligaza>. W ten sposób uwspólniasz wagi modelu dla konkretnych ligaz (np. CRBN ma inną geometrię wyjścia niż VHL).

Sekwencja aminokwasów wiążących (Średniozaawansowane): Zamiast całej struktury białka, wyciągasz (z bazy PDB) 10-15 aminokwasów, które tworzą wejście do kieszeni wiążącej. Aminokwasy to litery (FASTA). Twój prompt wygląda wtedy tak: [POCKET_TARGET_ACDEFGH] [POCKET_E3_YTRW] [L_15] <Głowica> <SEP> <Ligaza>. Transformery świetnie radzą sobie z korelowaniem sekwencji aminokwasów ze strukturą SMILES (np. uczy się, że jeśli w kieszeni jest hydrofobowa Leucyna, łącznik w tym miejscu też powinien być hydrofobowy).

Proste ulepszenia (Low-Hanging Fruits) do obecnego pipeline'u
Żeby drastycznie podnieść jakość generowanych PROTAC-ów bez przepisywania połowy kodu, rozważ te trzy modyfikacje:

1. SELFIES zamiast SMILES (Priorytet)
SMILES nie ma ścisłej gramatyki. Model może wygenerować C1CC(C)CC, zapominając o zamknięciu pierścienia 1. Biblioteka SELFIES to matematycznie bezpieczna alternatywa. Nawet losowy ciąg tokenów SELFIES zawsze złoży się w poprawną chemicznie cząsteczkę (Chemical Validity 100%). Wystarczy w data_prep.py owinąć generowanie SMILES w funkcję selfies.encoder(smiles).

2. Tokeny właściwości fizykochemicznych (ADMET Conditioning)
Częsty problem z AI w PROTAC-ach to generowanie "cegieł" – cząsteczek o masie >1000 Da, które mają zerową rozpuszczalność (logP > 8) i nigdy nie przenikną przez błonę komórkową.

W data_prep.py oblicz z RDKit parametry odciętego łącznika (lub całej cząsteczki): TPSA, logP, czy liczbę wiązań rotowalnych.

Dodaj je na początku wejścia: [L_15] [LOGP_HIGH] [ROT_BONDS_5].

Przy inferencji (generowaniu nowych leków) zażądasz od modelu wymarzonego profilu: "Daj mi łącznik na 15 atomów o niskim logP i małej liczbie wiązań rotowalnych".

3. Curriculum Learning (Nauka stopniowa)
Transformery łatwiej uczą się lokalnych zależności, a trudniej globalnych. Jeśli masz zbiór ChEMBL posortowany losowo, wymieszaj go tak, aby w pierwszej epoce model trenował się najpierw na bardzo krótkich łącznikach (1-5 atomów). Jak załapie podstawową "składnię" łączenia dwóch fragmentów, w połowie epoki zacznij podawać mu coraz dłuższe i bardziej skomplikowane węglowodory (do 25 atomów). Wymaga to tylko posortowania ramki danych w data_prep.py po długości wyciętego fragmentu.
# Mini-projekt Big Data "Uber kontra Lyft: kto zarabia na kursie w Nowym Jorku?"

Projekt zaliczeniowy z przedmiotu Wstęp do BIG DATA (Technologie Webowe i IoT).

* **Temat:** #13 *Uber kontra żółta taksówka: kto zarabia na kursie w Nowym Jorku?* (analiza przewozów High Volume For-Hire Vehicle)
* **Autor:** Maksym Korshun (nr albumu: `22628`)
* **Środowisko:** Python 3.14, `uv`, Polars, DuckDB, Marimo, Altair

---

## 1. Źródło i licencja danych

1. **Zbiór główny (Przejazdy HVFHS):**
   * **Źródło:** [NYC Taxi and Limousine Commission (TLC) - High Volume For-Hire Vehicle Trip Records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
   * **Okres:** czerwiec - sierpień 2026 r. (3 miesiące)
   * **Licencja:** NYC Open Data Terms of Use (Domena publiczna)
   * **Skala:** 62 190 597 wierszy surowych (1.52 GB w 3 plikach Parquet).

2. **Zbiór pomocniczy 1 (Strefy taksówkowe):**
   * **Źródło:** NYC TLC Taxi Zone Lookup Table `taxi_zone_lookup.csv`
   * **Zastosowanie:** Mapowanie identyfikatorów stref `PULocationID`, `DOLocationID` na dzielnice Nowego Jorku `PU_borough`, `DO_borough`.

3. **Zbiór pomocniczy 2 (Dane pogodowe):**
   * **Źródło:** Open-Meteo Historical Weather API (stacja Central Park: `40.7829° N, 73.9654° W`)
   * **Licencja:** Creative Commons Attribution 4.0 International
   * **Zastosowanie:** Integracja godzinowych opadów deszczu (deszcz >= 0.5 mm/h) w celu analizy wpływu zjawisk atmosferycznych na popyt i marże.

---

## 2. Instrukcja uruchomienia

Projekt jest w pełni powtarzalny dzięki menedżerowi pakietów `uv` oraz plikowi blokady `uv.lock`.

### Krok 1: Klonowanie i instalacja zależności
```bash
git clone ..
cd projekt/
uv sync
```

### Krok 2: Uruchomienie potoku danych
Notatniki Marimo należy uruchamiać sekwencyjnie:

```bash
# Pobranie danych surowych do data/raw/
uv run marimo edit notebooks/01_pozyskanie.py

# Audyt jakości, czyszczenie i zapis do data/processed/fhvhv_clean.parquet
uv run marimo edit notebooks/02_jakosc.py

# Analiza biznesowa, pomiary wydajności i wykresy Altair
uv run marimo edit notebooks/03_analiza.py
```

---

## 3. Struktura repozytorium

```text
projekt/
├── pyproject.toml
├── .python-version           # 3.14
├── uv.lock
├── README.md                 # Pełny opis projektu, wnioski, instrukcja, sekcja AI
├── .gitignore 
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_pozyskanie.py
│   ├── 02_jakosc.py 
│   └── 03_analiza.py
└── docs/
```

---

## 4. Wykorzystanie narzędzi Big Data i pomiar

1. **Format kolumnowy i optymalizacja pamięci:**
   * Dane robocze zapisano w formacie **Parquet** z kompresją **zstd (level 3)** oraz podziałem na grupy **`row_group_size = 1_000_000`**.
   * Wyeliminowano obciążenie RAM: kolumny tekstowe zmapowano na `pl.Enum` (kod przewoźnika) oraz `pl.Categorical` (bazy, dzielnice).
   * Zastosowano `sink_parquet`, dzięki czemu 62.1 mln wierszy przetworzono i zapisano w 31.3 sekundy przy zużyciu poniżej 1.5 GB RAM.

2. **Benchmark silników analitycznych:**
   Wykonano identyczne, złożone zapytanie agregujące (grupy, sumy finansowe, mediany, marża) na 62.1 mln wierszy bezpośrednio na pliku Parquet:
   * **DuckDB:** 2.27 s
   * **Polars Lazy:** 4.19 s
   * **Interpretacja:** DuckDB okazał się niemal dwukrotnie szybszy w czystych agregacjach OLAP dzięki wyspecjalizowanemu wektorowemu skanowaniu kolumnowemu, podczas gdy Polars zapewnił bezproblemowy, modularny potok przekształceń potokowych. Wyniki obu silników były w 100% zgodne.

---

## 5. Kluczowe wnioski biznesowe

Na podstawie analizy 62 135 810 zrealizowanych kursów zdefiniowano 4 kluczowe wnioski poparte liczbami:

1. **Wysoka marża  platformy:**
   * **Uber (`HV0003`)** kontroluje **72.8%** rynku (45.2 mln kursów, 1.28 mld USD obrotu) i pobiera średnią marżę **22.53%** od opłaty bazowej.
   * **Lyft (`HV0005`)** kontroluje **27.2%** rynku (16.9 mln kursów, 444 mln USD obrotu) i pobiera marżę **24.57%**. Pasażerowie Lyfta zostawiają jednak relatywnie wyższe napiwki (**5.31%** vs **4.34%** w Uberze).

2. **Paradoks godzin szczytu:**
   * Najniższą marżę platformy odnotowują w wieczornym szczycie o **19:00 (21.09%)**, a najwyższą w nocy o **4:00 (26.69%)**.
   * Wynika to ze strategii rynkowej: w godzinach szczytu platformy zmuszone są oddawać kierowcom większą część opłaty w postaci dopłat i mnożników, aby zachęcić ich do wyjazdu na ulice.

3. **Nierówność terytorialna (Manhattan kontra Bronx):**
   * Czas podjazdu auta w Bronksie wynosi medianowo 3.93 min, czyli jest aż o **28% dłuższy** niż na Manhattanie, tam jest 3.08 min. W 10% najtrudniejszych przypadków (p90) oczekiwanie w Bronksie wynosi niemal 10 minut.
   * Stawka kierowcy za milę wynosi na Manhattanie 5.50 USD/milę, podczas gdy w Bronksie zaledwie 4.80 USD/milę, o 13% mniej.

4. **Wpływ pogody:**
   * W badanym okresie zarejestrowano 5.56 mln kursów podczas opadów deszczu.
   * W czasie deszczu stawka pasażera za milę rośnie z 6.49 USD do 6.95 USD (+7.1%), a czas oczekiwania wydłuża się o **+8.0%** (z 3.50 do 3.78 min).

### Ograniczenia analizy:
* Rejestr TLC zawiera przychód kierowcy brutto (`driver_pay`), czyli nie uwzględnia kosztów paliwa, amortyzacji auta, rat leasingowych ani podatków dochodowych.
* Dane nie rejestrują tzw. pustego przebiegu, czyli czasu i kilometrów spędzonych na poszukiwaniu kolejnego zlecenia.

---

## 6. Wykorzystanie narzędzi AI

Zgodnie z punktem 8 regulaminu projektu, poniżej przedstawiono zestawienie wykorzystania asystentów AI:

* **Wykorzystane narzędzia:** Gemini Flash 3.8 high, Claude Sonnet 5.5.
* **Zakres wykorzystania:**
  1. Pomoc w opracowaniu logicznych kryteriów wykrywania anomalii w 25 kolumnach TLC.
  2. Diagnoza i eliminacja błędu OutOfMemory (przejście z operacji blokujących `sort`/`unique` w RAM na `sink_parquet`).
  3. Przygotowanie kodu integrującego dane z API Open-Meteo z szeregiem czasowym przejazdów.
* **Przykładowe zapytania (prompty):**
  * *"Zaproponuj 10 warunków logicznych i domenowych, jak sprawdzić potencjalne błędne dane i anomalie w kolumnach zbioru NYC TLC HVFHS"*
  * *"Jak przepisać potok przetwarzania 62 milionów wierszy w Polars Lazy, aby zapisać go do Parquet przez sink_parquet bez przekroczenia 24 GB RAM?"*


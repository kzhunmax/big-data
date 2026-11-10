import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import marimo as mo
    import polars as pl

    return Path, mo, pl


@app.cell
def _(Path, mo, pl):
    RAW_DIR = Path("data/raw")
    PROCESSED_DIR = Path("data/processed")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    lf = pl.scan_parquet(RAW_DIR / "fhvhv_tripdata_*.parquet")
    schema = lf.collect_schema()
    total_rows = lf.select(pl.len()).collect().item()

    mo.md(
        f"""
        # 02. Jakość danych i czyszczenie

        * Liczba wierszy w plikach surowych: **{total_rows:,}**
        * Liczba kolumn: **{len(schema)}**
        """
    )
    return PROCESSED_DIR, RAW_DIR, lf, schema, total_rows


@app.cell
def _(lf, pl, schema, total_rows):
    null_counts = (
        lf.select([pl.col(c).null_count().alias(c) for c in schema.names()])
        .collect()
        .transpose(
            include_header=True,
            header_name="kolumna",
            column_names=["null_count"],
        )
        .with_columns(
            (pl.col("null_count") / total_rows * 100)
            .round(4)
            .alias("null_pct")
        )
        .sort("null_count", descending=True)
    )
    cols_with_nulls = null_counts.filter(pl.col("null_count") > 0).height
    return cols_with_nulls, null_counts


@app.cell
def _(cols_with_nulls, mo, null_counts):
    mo.vstack(
        [
            mo.md("### 1. Braki danych (Null values)"),
            null_counts,
            mo.md(
                f"""
            **Wnioski z audytu braków:**
            * Kolumny z wartościami `null`: **{cols_with_nulls}** z {null_counts.height}.
            * `originating_base_num`: brak wartości oznacza, że kurs był realizowany przez tę samą bazę, do której wpłynęło zamówienie (`dispatching_base_num`). Nie jest to błąd danych i wierszy tych nie wolno usuwać.
            * `on_scene_datetime`: pole opcjonalne w starszej dokumentacji, w badanym zbiorze liczba braków jest znikoma (szczegóły w tabeli powyżej).
            * Pozostałe kolumny biznesowe (kwoty, czasy, lokalizacje) są kompletne.
            """
            ),
        ]
    )
    return


@app.cell
def _(lf, pl, schema):
    # Audyt zakresu dat znaczników czasowych
    dt_cols = [c for c, t in schema.items() if t == pl.Datetime]
    dt_stats = (
        lf.select(
            [
                expr
                for c in dt_cols
                for expr in (
                    pl.col(c).min().alias(f"{c}__min"),
                    pl.col(c).max().alias(f"{c}__max"),
                )
            ]
        )
        .collect()
        .row(0, named=True)
    )
    date_profile = pl.DataFrame(
        [
            {
                "kolumna": c,
                "min_datetime": str(dt_stats[f"{c}__min"]),
                "max_datetime": str(dt_stats[f"{c}__max"]),
            }
            for c in dt_cols
        ]
    )
    return (date_profile,)


@app.cell
def _(date_profile, mo):
    mo.vstack([
        mo.md("### 2. Zakresy dat i weryfikacja okresu"),
        date_profile,
        mo.md(
            """
            **Wnioski z audytu znaczników czasu:**
            * Sprawdzono horyzont czasowy wszystkich kolumn typu Datetime.
            * Wszystkie rekordy mieszczą się w poprawnym przedziale czasowym, brak anomalnych lat lub uszkodzonych znaczników czasu.
            """
        ),
    ])
    return


@app.cell
def _(lf, pl, schema):
    # Kolumny liczbowe (metryki fizyczne i finansowe)
    num_cols = [c for c, t in schema.items() if t.is_numeric()]
    stats = ["min", "p01", "p50", "p99", "max"]

    stats_exprs = [
        expr
        for c in num_cols
        for expr in (
            pl.col(c).min().alias(f"{c}__min"),
            pl.col(c).quantile(0.01).alias(f"{c}__p01"),
            pl.col(c).median().alias(f"{c}__p50"),
            pl.col(c).quantile(0.99).alias(f"{c}__p99"),
            pl.col(c).max().alias(f"{c}__max"),
        )
    ]

    stats_row = lf.select(stats_exprs).collect().row(0, named=True)

    numeric_profile = pl.DataFrame(
        [
            {
                "kolumna": c,
                **{
                    s: (
                        None
                        if stats_row[f"{c}__{s}"] is None
                        else round(float(stats_row[f"{c}__{s}"]), 2)
                    )
                    for s in stats
                },
            }
            for c in num_cols
        ]
    )
    return (numeric_profile,)


@app.cell
def _(mo, numeric_profile):
    mo.vstack([
        mo.md("### 3. Rozkład wartości numerycznych (Percentyle: min, p01, p50, p99, max)"),
        numeric_profile,
        mo.md(
            """
            **Wnioski z audytu wartości numerycznych:**
            * **Wartości ujemne (`base_passenger_fare < 0`, `driver_pay < 0`):** występują korekty rozliczeniowe lub zwroty. Należy je odrzucić, ponieważ nie reprezentują faktycznie zrealizowanych kursów i zniekształcają wskaźnik marży.
            * **Wartości zerowe (`trip_miles == 0`, `trip_time == 0`):** anulowane natychmiastowo przejazdy lub błędy rejestracji startu.
            * **Wartości zerowe opłaty (`base_passenger_fare == 0`):** darmowe przejazdy promocyjne lub anulowania, które nie mogą służyć do wyliczania procentowej marży platformy.
            * **Mediana (`p50`) czy Średnia?:** mediana pokazuje typowy poziom opłat bez zniekształcenia przez wartości skrajne.
            """
        ),
    ])
    return


@app.cell
def _(lf, pl, total_rows):
    # Wyrażenia pomocnicze do weryfikacji fizyki i chronologii
    trip_duration_from_ts = (
        pl.col("dropoff_datetime") - pl.col("pickup_datetime")
    ).dt.total_seconds()
    wait_duration_from_ts = (
        pl.col("on_scene_datetime") - pl.col("request_datetime")
    ).dt.total_seconds()
    speed_mph = pl.col("trip_miles") / (pl.col("trip_time") / 3600.0)

    # Definicja testów jakościowych
    time_physics_checks = {
        "dropoff_before_pickup": pl.col("dropoff_datetime") < pl.col("pickup_datetime"),
        "speed_over_100mph": (pl.col("trip_time") > 0) & (speed_mph > 100),
        "duration_mismatch_over_15m": (trip_duration_from_ts - pl.col("trip_time")).abs() > 900,
        "on_scene_before_request": wait_duration_from_ts < 0,
        "pickup_before_request": pl.col("pickup_datetime") < pl.col("request_datetime"),
        "on_scene_after_pickup": pl.col("on_scene_datetime") > pl.col("pickup_datetime"),
    }

    check_counts = (
        lf.select([expr.sum().alias(name) for name, expr in time_physics_checks.items()])
        .collect()
        .row(0, named=True)
    )

    # Klasyfikacja: HARD (do usunięcia) vs SOFT (unieważnienie metryki wait_s)
    time_physics_report = pl.DataFrame(
        [
            {
                "regula": name,
                "typ": (
                    "HARD"
                    if name in ["dropoff_before_pickup", "speed_over_100mph", "duration_mismatch_over_15m"]
                    else "SOFT"
                ),
                "liczba_wierszy": check_counts[name],
                "procent": round(check_counts[name] / total_rows * 100, 4),
            }
            for name in time_physics_checks
        ]
    )
    return (
        speed_mph,
        time_physics_report,
        trip_duration_from_ts,
        wait_duration_from_ts,
    )


@app.cell
def _(mo, time_physics_report):
    mo.vstack([
        mo.md("### 4. Chronologia zdarzeń i fizyka ruchu"),
        time_physics_report,
        mo.md(
            """
            **Uzasadnienie decyzji (klasyfikacja HARD vs SOFT):**
            * **Reguły HARD (usunięcie wiersza):**
              - `dropoff_before_pickup` oraz `speed_over_100mph`: fizyczna niemożliwość (błędy zegara GPS).
              - `duration_mismatch_over_15m`: rozbieżność między czasem trwania kursu wg licznika (`trip_time`) a różnicą znaczników czasu przekraczająca 15 minut oznacza błąd sesji pomiarowej.
            * **Reguły SOFT (zachowanie kursu, unieważnienie czasu oczekiwania):**
              - `on_scene_before_request` oraz `pickup_before_request`: typowe dla kursów rezerwowanych z wyprzedzeniem (Uber Reserve) lub postoju na lotnisku. Sam kurs i finanse są w 100% poprawne, jednak metryka `wait_s` dla tych wierszy zostanie ustawiona na `null`.
            """
        ),
    ])
    return


@app.cell
def _(lf, pl, total_rows):
    # Klucz złożony definiujący unikalny przejazd (Natural Composite Key)
    DUP_KEY = [
        "hvfhs_license_num",
        "request_datetime",
        "pickup_datetime",
        "dropoff_datetime",
        "PULocationID",
        "DOLocationID",
        "trip_miles",
        "base_passenger_fare",
        "driver_pay",
    ]

    unique_count = lf.select(DUP_KEY).unique().select(pl.len()).collect().item()
    duplicate_count = total_rows - unique_count
    return duplicate_count, unique_count


@app.cell
def _(duplicate_count, mo, total_rows, unique_count):
    mo.vstack([
        mo.md("### 5. Duplikaty"),
        mo.md(
            f"""
            * Wszystkie wiersze w zbiorze: **{total_rows:,}**
            * Unikalne przejazdy (wg klucza złożonego `DUP_KEY`): **{unique_count:,}**
            * Liczba wykrytych duplikatów: **{duplicate_count:,}** ({duplicate_count / total_rows * 100:.6f}%)

            **Wniosek:**
            Zbiór charakteryzuje się bardzo wysoką unikalnością danych (liczba duplikatów stanowi zaledwie {duplicate_count / total_rows * 100:.6f}% zbioru).
            """
        ),
    ])
    return


@app.cell
def _(
    lf,
    pl,
    speed_mph,
    total_rows,
    trip_duration_from_ts,
    wait_duration_from_ts,
):
    fees = [
        "tolls",
        "bcf",
        "sales_tax",
        "congestion_surcharge",
        "airport_fee",
        "tips",
        "cbd_congestion_fee",
    ]

    # Reguły bezwzględnego odrzucenia wiersza (HARD)
    HARD_RULES = {
        "fare_negative": pl.col("base_passenger_fare") < 0,
        "fare_zero": pl.col("base_passenger_fare") == 0,
        "driver_pay_nonpositive": pl.col("driver_pay") <= 0,
        "trip_time_nonpositive": pl.col("trip_time") <= 0,
        "trip_miles_nonpositive": pl.col("trip_miles") <= 0,
        "any_fee_negative": pl.any_horizontal([pl.col(f) < 0 for f in fees]),
        "dropoff_before_pickup": pl.col("dropoff_datetime") < pl.col("pickup_datetime"),
        "speed_over_100mph": (pl.col("trip_time") > 0) & (speed_mph > 100),
        "duration_mismatch_over_15m": (trip_duration_from_ts - pl.col("trip_time")).abs() > 900,
    }

    # Reguły niekrytyczne (SOFT): zachowujemy wiersz, unieważniamy wait_s
    SOFT_RULES = {
        "on_scene_null": pl.col("on_scene_datetime").is_null(),
        "wait_negative": wait_duration_from_ts < 0,
        "wait_over_3h": wait_duration_from_ts > 3 * 3600,
        "pickup_before_request": pl.col("pickup_datetime") < pl.col("request_datetime"),
        "on_scene_after_pickup": pl.col("on_scene_datetime") > pl.col("pickup_datetime"),
    }

    # Zagregowane maski logiczne
    hard_filter = ~pl.any_horizontal([expr.fill_null(False) for expr in HARD_RULES.values()])
    soft_any = pl.any_horizontal([expr.fill_null(False) for expr in SOFT_RULES.values()])

    rule_counts = (
        lf.select(
            [
                *[expr.sum().alias(k) for k, expr in HARD_RULES.items()],
                *[expr.sum().alias(k) for k, expr in SOFT_RULES.items()],
            ]
        )
        .collect()
        .row(0, named=True)
    )

    rules_summary_df = pl.DataFrame(
        [
            {
                "kategoria": "HARD",
                "regula": k,
                "wiersze": rule_counts[k],
                "procent": round(rule_counts[k] / total_rows * 100, 4),
            }
            for k in HARD_RULES
        ]
        + [
            {
                "kategoria": "SOFT",
                "regula": k,
                "wiersze": rule_counts[k],
                "procent": round(rule_counts[k] / total_rows * 100, 4),
            }
            for k in SOFT_RULES
        ]
    )
    return hard_filter, rules_summary_df, soft_any


@app.cell
def _(mo, rules_summary_df):
    mo.vstack([
        mo.md("### 6. Zestawienie reguł czyszczenia (Konsolidacja HARD i SOFT)"),
        rules_summary_df,
        mo.md(
            """
            **Strategia decyzyjna audytu jakości:**
            * Wszystkie reguły **HARD** są łączone alternatywą logiczną `OR`. Wiersze naruszające którekolwiek z tych kryteriów zostaną trwale odrzucone.
            * Reguły **SOFT** nie powodują usunięcia kursu, chronią jedynie statystyki czasu oczekiwania przed zafałszowaniem.
            """
        ),
    ])
    return


@app.cell
def _(RAW_DIR, hard_filter, lf, pl, soft_any, wait_duration_from_ts):
    # Wczytanie słownika stref taksówkowych (Taxi Zones Lookup)
    zones = pl.read_csv(RAW_DIR / "taxi_zone_lookup.csv").lazy().select(
        pl.col("LocationID").cast(pl.Int32),
        pl.col("Borough").alias("borough"),
    )

    flags = [
        "shared_request_flag",
        "shared_match_flag",
        "access_a_ride_flag",
        "wav_request_flag",
        "wav_match_flag",
    ]

    # Czysty potok strumieniowy (Out-of-Core) bez operacji blokujących RAM
    cleaned_lf = (
        lf.filter(hard_filter)
        .join(
            zones.rename({"LocationID": "PULocationID", "borough": "PU_borough"}),
            on="PULocationID",
            how="left",
        )
        .join(
            zones.rename({"LocationID": "DOLocationID", "borough": "DO_borough"}),
            on="DOLocationID",
            how="left",
        )
        .with_columns(
            # 1. Bezpieczny czas oczekiwania (wyzerowany dla anomalii SOFT)
            pl.when(~soft_any).then(wait_duration_from_ts).otherwise(None).alias("wait_s"),
            # 2. Optymalizacja typów: Enum i Categorical
            pl.col("hvfhs_license_num").cast(pl.Enum(["HV0002", "HV0003", "HV0004", "HV0005"])),
            pl.col("dispatching_base_num", "originating_base_num").cast(pl.Categorical),
            pl.col("PU_borough", "DO_borough").fill_null("Unknown").cast(pl.Categorical),
            # 3. Konwersja flag tekstowych Y/N do typu Boolean
            *[(pl.col(f) == "Y").alias(f) for f in flags],
        )
    )
    return (cleaned_lf,)


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="Uruchom czyszczenie i zapis do Parquet")
    mo.vstack([
        mo.md("### 7. Zapis oczyszczonych danych do Parquet"),
        mo.md(
            """
            Kliknij przycisk poniżej, aby uruchomić przetwarzanie strumieniowe i wygenerować plik:
            `data/processed/fhvhv_clean.parquet`

            * Zastosowany format: **Parquet** z kompresją **zstd (poziom 3)**.
            * Rozmiar grup: **`row_group_size = 1_000_000`** (efektywny odczyt blokowy).
            * Przetwarzanie: **strumieniowe (Out-of-Core Streaming)** o niskim zużyciu RAM.
            """
        ),
        run_button,
    ])
    return (run_button,)


@app.cell
def _(PROCESSED_DIR, RAW_DIR, cleaned_lf, mo, pl, run_button, total_rows):
    import time

    mo.stop(not run_button.value, mo.md("_Oczekiwanie na kliknięcie przycisku uruchomienia zapisu..._"))

    OUT_PATH = PROCESSED_DIR / "fhvhv_clean.parquet"
    t0 = time.perf_counter()

    cleaned_lf.sink_parquet(
        OUT_PATH,
        compression="zstd",
        compression_level=3,
        row_group_size=1_000_000,
    )
    elapsed_s = time.perf_counter() - t0

    # Odczyt metadanych pliku przetworzonego (Przed / Po)
    after_lf = pl.scan_parquet(OUT_PATH)
    after_rows = after_lf.select(pl.len()).collect().item()
    removed_rows = total_rows - after_rows

    raw_size_gb = sum(p.stat().st_size for p in RAW_DIR.glob("fhvhv_tripdata_*.parquet")) / 1e9
    clean_size_gb = OUT_PATH.stat().st_size / 1e9
    null_wait_rows = after_lf.select(pl.col("wait_s").null_count()).collect().item()

    summary_df = pl.DataFrame(
        {
            "metryka": [
                "Liczba wierszy",
                "Rozmiar na dysku [GB]",
                "Wiersze z NULL w wait_s",
            ],
            "przed_czyszczeniem": [
                f"{total_rows:,}",
                f"{raw_size_gb:.2f} GB",
                "-",
            ],
            "po_czyszczeniu": [
                f"{after_rows:,}",
                f"{clean_size_gb:.2f} GB",
                f"{null_wait_rows:,}",
            ],
            "roznica": [
                f"-{removed_rows:,} (-{removed_rows / total_rows * 100:.3f}%)",
                f"{clean_size_gb - raw_size_gb:+.2f} GB",
                "-",
            ],
        }
    )

    mo.vstack([
        mo.md(f"**Czyszczenie i zapis zakończone sukcesem w {elapsed_s:.1f} s!**"),
        mo.md("#### Raport jakości: Porównanie Przed / Po:"),
        summary_df,
    ])
    return


if __name__ == "__main__":
    app.run()

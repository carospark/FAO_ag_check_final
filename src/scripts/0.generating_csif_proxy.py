from pkg import first_clean, fxs 
from pathlib import Path
import pandas as pd

if __name__ == "__main__":
    BASE = Path("/path/to/data_root")   # parent dir that contains per-country folders
    allcountries = first_clean(BASE)

    results = []
    failed_countries = []

    for c in allcountries:
        try:
            start_path = str(BASE / c)  # path to this country's data folder
            print(f"Running {c} with start={start_path}")

            final = fxs.run_like_hocker(start_path)  # returns a DataFrame or None

            if final is None or (hasattr(final, "empty") and final.empty):
                print(f"[WARN] {c}: got None/empty result, skipping.")
                failed_countries.append(c)
                continue

            # add country for traceability (if not already there)
            if "_loop_country" not in final.columns:
                final = final.assign(_loop_country=c)

            results.append(final)

        except Exception as e:
            print(f"[ERROR] {c}: {e}")
            failed_countries.append(c)

    print("\nDone.\nFailed countries:", failed_countries)

    combined = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    # optional: save
    # combined.to_csv("yields.csv", index=False)

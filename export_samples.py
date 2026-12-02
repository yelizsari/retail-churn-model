"""data/*.parquet'tan, açıp incelemek için küçük ama tutarlı bir örnek çıkar.

Rastgele 500 müşterinin TÜM geçmişi alınır (işlemler, segment geçmişi, profil),
böylece bir müşteriyi baştan sona takip edebilirsin.
    python export_samples.py  ->  samples/*.csv  +  samples/ornek_veri.xlsx
"""
from pathlib import Path

import pandas as pd

N_CUSTOMERS = 500
out = Path("samples")
out.mkdir(exist_ok=True)

customers = pd.read_parquet("data/customers.parquet")
ids = pd.concat([
    customers[customers.customer_type == "individual"].customer_id.sample(N_CUSTOMERS - 10, random_state=7),
    customers[customers.customer_type == "corporate"].customer_id.sample(10, random_state=7),
])
tables = {
    "customers": customers[customers.customer_id.isin(ids)],
    "transactions": pd.read_parquet("data/transactions.parquet", filters=[("customer_id", "in", ids.tolist())]),
    "segment_history": pd.read_parquet("data/segment_history.parquet", filters=[("customer_id", "in", ids.tolist())]),
    "segment_thresholds": pd.read_parquet("data/segment_thresholds.parquet"),
    "stores": pd.read_parquet("data/stores.parquet"),
}
with pd.ExcelWriter(out / "ornek_veri.xlsx") as xl:
    for name, df in tables.items():
        df = df.sort_values(df.columns[:2].tolist()) if name != "stores" else df
        df.to_csv(out / f"{name}.csv", index=False)
        df.to_excel(xl, sheet_name=name, index=False)
        print(f"{name:>18}: {len(df):>6,} satır")

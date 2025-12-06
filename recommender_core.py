import os
import pandas as pd
import numpy as np
import gdown

from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


#BASE_DIR = os.path.dirname(os.path.abspath(__file__))
#DATA_DIR = os.path.join(BASE_DIR, "data")

#OBJECTS_PATH = os.path.join(DATA_DIR, "objects.csv")
#INVESTMENTS_PATH = os.path.join(DATA_DIR, "investments.csv")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_cache")
os.makedirs(DATA_DIR, exist_ok=True)

OBJECTS_FILE_ID = "1k0q3rdHrxMLWqkj-aSfduIimroQwil9p"
INVESTMENTS_FILE_ID = "17YssQejMdAIKXghlbc8X2g46T4fjzA3u"

def download_from_drive(file_id: str, filename: str) -> str:
    """
    Download a file from Google Drive using its file ID and save it
    under data_cache/. Returns the local path.
    """
    url = f"https://drive.google.com/uc?id={file_id}"
    dest_path = os.path.join(DATA_DIR, filename)

    if not os.path.exists(dest_path):
        gdown.download(url, dest_path, quiet=False)
    return dest_path


# Download once and load
OBJECTS_PATH = download_from_drive(OBJECTS_FILE_ID, "objects.csv")
INVESTMENTS_PATH = download_from_drive(INVESTMENTS_FILE_ID, "investments.csv")

objects_df = pd.read_csv(OBJECTS_PATH, low_memory=False)
investments_df = pd.read_csv(INVESTMENTS_PATH, low_memory=False)



N_COMPONENTS = 64  # latent dimension for collaborative filtering


# Load Data

print("Loading data...")
objects_df = pd.read_csv(OBJECTS_PATH, low_memory=False)
investments_df = pd.read_csv(INVESTMENTS_PATH, low_memory=False)

# Companies: entity_type == "Company"
companies_df = objects_df[objects_df["entity_type"] == "Company"].copy()

# Investors: financial orgs with id starting with 'f:'
investors_df = objects_df[objects_df["id"].str.startswith("f:")].copy()
investors_df = investors_df.rename(columns={"id": "investor_object_id"})

print(f"Total companies: {len(companies_df)}")
print(f"Total investors (funds / financial orgs): {len(investors_df)}")

# Build interaction matrix 

# Keep only investments with investor and company in our sets
investments_clean = investments_df.copy()
investments_clean = investments_clean[
    investments_clean["funded_object_id"].str.startswith("c:")
]
investments_clean = investments_clean[
    investments_clean["investor_object_id"].str.startswith("f:")
]

# Filter to those that exist in objects_df
valid_company_ids = set(companies_df["id"])
valid_investor_ids = set(investors_df["investor_object_id"])

investments_clean = investments_clean[
    investments_clean["funded_object_id"].isin(valid_company_ids)
]
investments_clean = investments_clean[
    investments_clean["investor_object_id"].isin(valid_investor_ids)
]

print(f"Investments after cleaning: {len(investments_clean)}")

# Create index mappings
company_ids = sorted(investments_clean["funded_object_id"].unique())
investor_ids = sorted(investments_clean["investor_object_id"].unique())

company_id_to_idx = {cid: i for i, cid in enumerate(company_ids)}
investor_id_to_idx = {iid: i for i, iid in enumerate(investor_ids)}

idx_to_company_id = {i: cid for cid, i in company_id_to_idx.items()}
idx_to_investor_id = {i: iid for iid, i in investor_id_to_idx.items()}

num_companies = len(company_ids)
num_investors = len(investor_ids)

print(f"Num companies in matrix: {num_companies}")
print(f"Num investors in matrix: {num_investors}")

# Build sparse interaction matrix M[investor, company]
rows = []
cols = []
data = []

for _, row in investments_clean.iterrows():
    inv_id = row["investor_object_id"]
    comp_id = row["funded_object_id"]
    i = investor_id_to_idx[inv_id]
    j = company_id_to_idx[comp_id]
    rows.append(i)
    cols.append(j)
    data.append(1.0)

M = csr_matrix((data, (rows, cols)), shape=(num_investors, num_companies))

print("Interaction matrix shape:", M.shape)

# Collaborative filtering via SVD 

#print("Fitting TruncatedSVD...")
k = min(N_COMPONENTS, min(M.shape) - 1)

svd = TruncatedSVD(n_components=k, random_state=42)

# Investor factors: U * S (size [num_investors, k])
investor_factors = svd.fit_transform(M)

# Company factors: V^T * S -> in sklearn, V^T is svd.components_
# We'll use components_.T to get [num_companies, k]
company_factors = svd.components_.T

print("Investor factors shape:", investor_factors.shape)
print("Company factors shape:", company_factors.shape)


#print("Fitting TruncatedSVD...")
#svd = TruncatedSVD(n_components=min(N_COMPONENTS, min(M.shape)-1), random_state=42)
#investor_factors = svd.fit_transform(M)        # shape [num_investors, k]
#company_factors = svd.transform(M.T)           # shape [num_companies, k], approximate

# Normalize for cosine similarity
investor_factors_norm = normalize(investor_factors)
company_factors_norm = normalize(company_factors)

print("Latent factors built.")


# Helper lookups 

company_meta = companies_df.set_index("id")[["name", "category_code", "country_code", "city", "state_code"]]
investor_meta = investors_df.set_index("investor_object_id")[["name", "category_code", "country_code", "city", "state_code"]]

def find_company_id_by_name(name, top_k=5):
    """Fuzzy search: return best-matching company ids for a text name."""
    sub = companies_df[companies_df["name"].str.contains(name, case=False, na=False)]
    return sub.head(top_k)[["id", "name", "category_code", "country_code"]]

def find_investor_id_by_name(name, top_k=5):
    sub = investors_df[investors_df["name"].str.contains(name, case=False, na=False)]
    return sub.head(top_k)[["investor_object_id", "name", "category_code", "country_code"]]


# Recommendation functions 

def recommend_investors_for_company(company_id: str, top_n: int = 10):
    """
    Given a company object id like 'c:1', return top N investors sorted by similarity in latent space.
    """
    if company_id not in company_id_to_idx:
        raise ValueError(f"Company id {company_id} not in interaction matrix.")
    j = company_id_to_idx[company_id]
    comp_vec = company_factors_norm[j].reshape(1, -1)  # [1, k]

    # Cosine similarity = dot product since vectors are normalized
    sims = investor_factors_norm @ comp_vec.T  # [num_investors, 1]
    sims = sims.ravel()

    top_idx = np.argsort(sims)[::-1][:top_n]
    results = []
    for idx in top_idx:
        inv_id = idx_to_investor_id[idx]
        meta = investor_meta.loc[inv_id] if inv_id in investor_meta.index else None
        results.append({
            "investor_id": inv_id,
            "investor_name": None if meta is None else meta["name"],
            "similarity": float(sims[idx]),
            "category_code": None if meta is None else meta["category_code"],
            "country_code": None if meta is None else meta["country_code"],
        })
    return pd.DataFrame(results)


def recommend_companies_for_investor(investor_id: str, top_n: int = 10):
    """
    Given an investor object id like 'f:371', return top N companies sorted by similarity.
    """
    if investor_id not in investor_id_to_idx:
        raise ValueError(f"Investor id {investor_id} not in interaction matrix.")
    i = investor_id_to_idx[investor_id]
    inv_vec = investor_factors_norm[i].reshape(1, -1)

    sims = company_factors_norm @ inv_vec.T  # [num_companies, 1]
    sims = sims.ravel()

    top_idx = np.argsort(sims)[::-1][:top_n]
    results = []
    for idx in top_idx:
        comp_id = idx_to_company_id[idx]
        meta = company_meta.loc[comp_id] if comp_id in company_meta.index else None
        results.append({
            "company_id": comp_id,
            "company_name": None if meta is None else meta["name"],
            "similarity": float(sims[idx]),
            "category_code": None if meta is None else meta["category_code"],
            "country_code": None if meta is None else meta["country_code"],
        })
    return pd.DataFrame(results)
    

print("Recommender ready. Use recommend_investors_for_company('c:1') or helper search functions.")
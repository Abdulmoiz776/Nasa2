from astroquery.mast import Observations

# Search for K2 observations
obs_table = Observations.query_criteria(obs_collection="K2", target_name="201324549")
print(obs_table)

# Download data products
products = Observations.get_product_list(obs_table[0])
manifest = Observations.download_products(products)
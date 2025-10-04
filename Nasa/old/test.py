import lightkurve as lk
import matplotlib.pyplot as plt

# Search for K2 data
search_result = lk.search_lightcurve('EPIC 201324549', mission='K2')
print(f"Found {len(search_result)} observations")

# Download light curve
lc = search_result[0].download()
lc.plot()
plt.show()

# Download target pixel file
tpf_search = lk.search_targetpixelfile('EPIC 201324549', mission='K2')
tpf = tpf_search[0].download()
tpf.plot()
plt.show()

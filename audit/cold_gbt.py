"""Cold-start info-matched GBT: same as C3 but trained on logs with the 100 cold candidate videos removed."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c_analysis import load_sims, c3, ROOT
Y, users, items, S, S100 = load_sims()
P = c3(Y, users, items, cold_items=100)
np.save(os.path.join(ROOT, "cold_gbt.npy"), P)
print("saved", P.shape)

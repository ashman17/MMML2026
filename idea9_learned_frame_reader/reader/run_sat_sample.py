"""Sample the SAT_train no-evidence regularizer into volume /data/sat_reg (CPU-only Modal job)."""
import json, sys
import modal
sys.path.insert(0, __import__("os").path.dirname(__file__))
from modal_reader import app, sat_train_sample
with modal.enable_output(), app.run():
    print(json.dumps(sat_train_sample.remote(500)))

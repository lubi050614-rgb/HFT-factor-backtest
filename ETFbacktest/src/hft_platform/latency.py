from bisect import bisect_right

import numpy as np


class EmpiricalLatency:
    """Use the most recent completed observation, with a constant warm-up."""
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            rows = f["data"]
            self.times = rows["resp_ts"].tolist()
            self.entry = (rows["exch_ts"]-rows["req_ts"]).tolist()
            self.response = (rows["resp_ts"]-rows["exch_ts"]).tolist()
        if not self.times or self.times!=sorted(self.times) or min(self.entry+self.response)<0:
            raise ValueError("Invalid historical latency observations")

    def delay(self,ts,kind,fallback):
        idx = bisect_right(self.times,ts)-1
        if idx<0:
            return fallback
        return (self.entry if kind=="entry" else self.response)[idx]

from typing import List

import pandas as pd


class BaseRetrieval:
    def retrieve(self, query: List[str], top_k: int = 5) -> pd.DataFrame:
        raise NotImplementedError("This method should be overridden by subclasses.")

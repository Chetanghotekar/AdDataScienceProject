"""Client for the deployed Watson ML scoring endpoint (REST, no SDK needed).

    from watson_scoring_client import WatsonScorer
    scorer = WatsonScorer()                 # reads IBM_API_KEY, WML_URL, DEPLOYMENT_ID
    out = scorer.score(df)                  # df has the 30 input columns -> probability, prediction, risk_category
"""
import os
import time

import pandas as pd
import requests

RISK_BANDS = {"low_max": 0.10, "medium_max": 0.25}
THRESHOLD = 0.185


def to_scores(response_json: dict, index, threshold=THRESHOLD, bands=RISK_BANDS) -> pd.DataFrame:
    """Convert a WML response ([[class, [p0, p1]], ...]) into a tidy frame with the business rules applied."""
    p = [v[1][1] for v in response_json["predictions"][0]["values"]]
    df = pd.DataFrame({"attrition_probability": p}, index=index)
    df["prediction"] = (df.attrition_probability >= threshold).astype(int)
    df["risk_category"] = pd.cut(df.attrition_probability, [-1, bands["low_max"], bands["medium_max"], 2],
                                 labels=["Low", "Medium", "High"], right=False).astype(str)
    return df


class WatsonScorer:
    def __init__(self, api_key=None, url=None, deployment_id=None, version="2021-05-01"):
        self.api_key = api_key or os.environ["IBM_API_KEY"]
        self.url = (url or os.environ["WML_URL"]).rstrip("/")
        self.deployment_id = deployment_id or os.environ["DEPLOYMENT_ID"]
        self.version = version
        self._tok, self._exp = None, 0

    def _token(self):
        if time.time() > self._exp - 60:
            r = requests.post("https://iam.cloud.ibm.com/identity/token", timeout=30,
                              data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": self.api_key})
            r.raise_for_status()
            j = r.json()
            self._tok, self._exp = j["access_token"], time.time() + int(j.get("expires_in", 3600))
        return self._tok

    def score(self, df: pd.DataFrame, **kw) -> pd.DataFrame:
        payload = {"input_data": [{"fields": list(df.columns), "values": df.astype(object).where(df.notna(), None).values.tolist()}]}
        r = requests.post(f"{self.url}/ml/v4/deployments/{self.deployment_id}/predictions", params={"version": self.version},
                          json=payload, headers={"Authorization": f"Bearer {self._token()}"}, timeout=60)
        r.raise_for_status()
        return to_scores(r.json(), df.index, **kw)

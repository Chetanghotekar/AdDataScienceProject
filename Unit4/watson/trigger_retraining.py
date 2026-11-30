"""Start a Watson Studio job run through the Watson Data API (used by drift_check.py or any scheduler/CI).

STATUS: endpoint shape follows the Watson Data API 'jobs' resource (POST /v2/jobs/{job_id}/runs?project_id=...).
Not run against a live account here - confirm path and body in the IBM 'Watson Data API' reference for your region.
"""
import argparse
import os

import requests


def iam_token(api_key):
    r = requests.post("https://iam.cloud.ibm.com/identity/token", timeout=30,
                      data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": api_key})
    r.raise_for_status()
    return r.json()["access_token"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", default=os.getenv("RETRAIN_JOB_ID"))
    ap.add_argument("--project-id", default=os.getenv("PROJECT_ID"))
    a = ap.parse_args(argv)
    url = f"{os.getenv('JOBS_API_URL', 'https://api.dataplatform.cloud.ibm.com')}/v2/jobs/{a.job_id}/runs"
    r = requests.post(url, params={"project_id": a.project_id}, json={"job_run": {}}, timeout=60,
                      headers={"Authorization": f"Bearer {iam_token(os.environ['IBM_API_KEY'])}"})
    r.raise_for_status()
    print("Job run started:", r.json().get("metadata", {}).get("asset_id", r.text[:200]))


if __name__ == "__main__":
    main()

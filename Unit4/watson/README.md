# IBM Watson Studio / watsonx.ai Runtime (Watson Machine Learning) – deployment & automation

> **Read this first – what is and is not verified**
> | Verified here (offline) | NOT verified here |
> |---|---|
> | Model trains and scores identically under the Watson-era library pins (scikit-learn 1.3.2, pandas 2.1.4) | Any call to a live IBM Cloud account (no credentials were available) |
> | Deploy/retrain logic, data validation, champion–challenger gate, drift (PSI) check: 6 automated tests incl. a mock SDK client | That IBM accepts the exact SDK arguments / runtime names in your region and plan |
> | `retrain_job.py --dry-run` runs end-to-end locally | Watson Studio job creation, scheduling and the Jobs REST call |
>
> IBM renames runtimes and SDK methods frequently. Use `client.software_specifications.list()` to confirm the runtime name, and the *ibm-watsonx-ai* docs for current method names. Expect to adjust a line or two on first run.

## 1. Architecture
```
 HR system extract ─► Watson Studio project (data asset: hr_attrition_clean.csv)
                          │
        ┌─────────────────┴──────────────────┐
        │ Job A: drift_check.py (weekly)      │── PSI > 0.25 ──► trigger_retraining.py ─┐
        │ Job B: retrain_job.py (monthly)  ◄──┴──────────────────────────────────────────┘
        │   validate data → train 12 candidates → 1-SE selection → champion/challenger gate
        └──► store model (version) in Deployment Space ──► update online deployment (same scoring URL)
                                                              │
 HR dashboard / HRIS  ──── REST: POST /ml/v4/deployments/<id>/predictions ◄┘   (see docs/API_Documentation.md)
```

## 2. One-time IBM Cloud setup
1. Create/choose an IBM Cloud account; provision **watsonx.ai Studio** (Watson Studio) and **watsonx.ai Runtime** (Watson Machine Learning). The Lite plan is enough for this dataset (note its monthly capacity-unit-hour limit).
2. Create a **Project** (do *not* make it Git-based – IBM lists "scheduling jobs is unsupported in git-based projects" as a known limitation) and a **Deployment Space** associated with your Runtime instance. Note the Space GUID and Project GUID.
3. Create an **IBM Cloud API key** (Manage → Access (IAM) → API keys).
4. `cp watson/config.example.env .env`, fill the values, `export $(grep -v '^#' .env | xargs)` (never commit `.env`).

## 3. Build a Watson-compatible model artefact
The pickled model must be produced with the library versions of the Watson runtime, otherwise deployment fails with a scikit-learn version error.
```bash
python -m venv .venv-watson && source .venv-watson/bin/activate
pip install -r watson/requirements-watson.txt
python src/train.py --out watson/build/artifacts           # model + metrics (verified to work with sklearn 1.3.2)
python watson/build_package.py                              # packages hr_preprocessing.py as a pip_zip
```
Why the package? The pipeline contains custom classes (`IQRCapper`, `FeatureEngineer`). They are pickled *by reference* to the module `hr_preprocessing`, which is absent from IBM's runtime. `ensure_software_spec()` uploads the package as a **package extension** and builds a **custom software specification** = IBM base runtime + that package.

## 4. Deploy (REST scoring endpoint)
```bash
python watson/deploy_to_watson.py --model watson/build/artifacts/models/attrition_model.joblib
```
Steps performed: package extension → custom software spec → `repository.store_model` (type `scikit-learn_1.3`) → `deployments.create` (online) → smoke test comparing 20 remote scores with local scores (must match to 1e-6). IDs go to `watson/deployment_info.json`; set `DEPLOYMENT_ID` from it.

Scoring: `curl`/Python examples are in **docs/API_Documentation.md §5**, or use `watson/watson_scoring_client.py`, which also converts probabilities into the Low/Medium/High bands.

## 5. Automated retraining with Watson Studio Jobs
Upload to the project (Assets → New asset / Upload): `src/train.py`, `src/hr_preprocessing.py`, `watson/wml_helpers.py`, `watson/retrain_job.py`, `watson/drift_check.py`, `watson/trigger_retraining.py` and the data asset `hr_attrition_clean.csv`.

**Job B – retraining** (monthly)
1. Assets → the script/notebook asset → *Create job* (script jobs and notebook jobs are both listed in IBM's docs; for a notebook job, paste `retrain_job.py` into cells and use `print()` – only text output is logged).
2. Environment: a Python 3.11 runtime matching your software spec.
3. Job variables: `IBM_API_KEY`, `WML_URL`, `SPACE_ID`, `DEPLOYMENT_ID`, `SRC_DIR` (folder with the uploaded .py files), `MIN_AUC_GAIN=0.005`.
4. Schedule: *Repeat → monthly*. (The schedule uses your browser's time zone.)
5. A non-zero exit code (bad data, failed smoke test) shows as a **failed run** – attach notifications in the job settings.

**Job A – drift monitor** (weekly): same steps with `drift_check.py --reference hr_attrition_clean.csv --current <latest extract> --trigger`; `--trigger` calls `trigger_retraining.py`, which POSTs to the Watson Data API (`/v2/jobs/{RETRAIN_JOB_ID}/runs?project_id=…`). Confirm that path in the IBM Watson Data API reference for your region.

**Safety rails built into `retrain_job.py`:** data validation (≥500 rows, 3–40 % attrition, ≤30 % missing per column, unique IDs) → champion/challenger gate (`should_promote`) → new model stored as a *new version* → deployment updated in place → post-deploy smoke test. The previous model asset stays in the space, so rollback = `update_deployment_model(client, deployment_id, old_model_id)`.

Local rehearsal without Watson: `python watson/retrain_job.py --dry-run --quick`.

## 6. Verification checklist (do these on a real account)
- [ ] `client.software_specifications.list()` contains the base runtime named in `SOFTWARE_SPEC_BASE`
- [ ] `deploy_to_watson.py` smoke test passes (remote == local probabilities)
- [ ] Score one employee through the REST URL with a bearer token
- [ ] Run Job B manually once; confirm the deployment's asset id changed (or the log says "keeping champion")
- [ ] Enable the schedule; check the next run appears under *Job runs*

## 7. Cost, security, cleanup
* Online deployments consume capacity units while running – delete test deployments (`client.deployments.delete(id)`).
* Keep the API key in job variables / a secrets manager, never in code or Git.
* Scores about employees are sensitive personal data: restrict space access to HR roles and keep audit logs.

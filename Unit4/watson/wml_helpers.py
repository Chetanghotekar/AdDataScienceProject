"""Thin helpers around the ibm-watsonx-ai SDK (successor of ibm-watson-machine-learning).

STATUS: written against the documented SDK calls (APIClient, software_specifications, package_extensions,
repository.store_model, deployments.create/update/score). It has been unit-tested with a mock client only -
it has NOT been run against a live IBM Cloud account. Method names change between SDK releases; if one fails,
check the ibm-watsonx-ai changelog (e.g. older releases use *_uid instead of *_id).
"""
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def get_client():
    from ibm_watsonx_ai import APIClient, Credentials
    creds = Credentials(url=os.environ["WML_URL"], api_key=os.environ["IBM_API_KEY"])
    return APIClient(creds, space_id=os.environ["SPACE_ID"])


def _first(obj, *names):
    """Call the first existing method (handles *_id vs *_uid renames across SDK versions)."""
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    raise AttributeError(f"none of {names} found on {type(obj).__name__}")


def ensure_software_spec(client, name="hr_attrition_sklearn13", base=None, package_zip=None):
    """Return the id of a custom software specification = IBM base runtime + our preprocessing package extension."""
    base = base or os.getenv("SOFTWARE_SPEC_BASE", "runtime-24.1-py3.11")
    get_by_name = _first(client.software_specifications, "get_id_by_name", "get_uid_by_name")
    existing = get_by_name(name)
    if existing and existing != "Not Found":
        return existing

    package_zip = Path(package_zip or HERE / "build" / "hr_preprocessing_pkg.zip")
    if not package_zip.exists():
        raise FileNotFoundError(f"{package_zip} missing - run `python watson/build_package.py` first")
    pk_names = client.package_extensions.ConfigurationMetaNames
    pkg = client.package_extensions.store(
        meta_props={pk_names.NAME: "hr_preprocessing_pkg", pk_names.DESCRIPTION: "Custom transformers for HR attrition model",
                    pk_names.TYPE: "pip_zip"},
        file_path=str(package_zip))
    pkg_id = _first(client.package_extensions, "get_id", "get_uid")(pkg)

    base_id = get_by_name(base)
    if not base_id or base_id == "Not Found":
        raise RuntimeError(f"Base software specification '{base}' not found; run client.software_specifications.list()")
    sw_names = client.software_specifications.ConfigurationMetaNames
    sw = client.software_specifications.store(
        meta_props={sw_names.NAME: name, sw_names.DESCRIPTION: "Base runtime + hr_preprocessing package",
                    sw_names.BASE_SOFTWARE_SPECIFICATION: {"guid": base_id}})
    sw_id = _first(client.software_specifications, "get_id", "get_uid")(sw)
    client.software_specifications.add_package_extension(sw_id, pkg_id)
    return sw_id


def store_model(client, pipeline, sw_spec_id, X_train, y_train, name, description="", cv_auc=None):
    mn = client.repository.ModelMetaNames
    props = {mn.NAME: name, mn.DESCRIPTION: description,
             mn.TYPE: os.getenv("MODEL_TYPE", "scikit-learn_1.3"),
             (mn.SOFTWARE_SPEC_ID if hasattr(mn, "SOFTWARE_SPEC_ID") else mn.SOFTWARE_SPEC_UID): sw_spec_id}
    if cv_auc is not None and hasattr(mn, "CUSTOM"):
        props[mn.CUSTOM] = {"cv_roc_auc": float(cv_auc)}
    details = client.repository.store_model(model=pipeline, meta_props=props, training_data=X_train, training_target=y_train)
    return _first(client.repository, "get_model_id", "get_model_uid")(details)


def create_deployment(client, model_id, name="attrition-online"):
    dn = client.deployments.ConfigurationMetaNames
    dep = client.deployments.create(model_id, meta_props={dn.NAME: name, dn.ONLINE: {}})
    return client.deployments.get_id(dep)


def update_deployment_model(client, deployment_id, new_model_id):
    """Point an existing online deployment at a new model version (no change of scoring URL)."""
    dn = client.deployments.ConfigurationMetaNames
    return client.deployments.update(deployment_id, changes={dn.ASSET: {"id": new_model_id}})


def score(client, deployment_id, df):
    payload = {"input_data": [{"fields": list(df.columns),
                               "values": df.astype(object).where(df.notna(), None).values.tolist()}]}
    resp = client.deployments.score(deployment_id, payload)
    return np.array([v[1][1] for v in resp["predictions"][0]["values"]])      # P(leave)

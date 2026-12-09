"""
Benchmark datasets.

Default ("openml"): tasks from two OpenML benchmark suites, TabArena v0.1
(used by the nanoTabPFN paper) and OpenML-CC18, filtered with the nanoTabPFN
rule: binary, at most 10 features, no missing values. We additionally require
a minority class of at least 12.5 %, so that every test fold (40 of 200 rows)
contains at least 5 minority examples; with fewer, ROC AUC per fold is mostly
noise. Datasets present in both suites are used once. Each dataset is
subsampled (stratified) to 200 rows. If fewer than 8 datasets pass, the
feature limit is relaxed to 15, then 20. Needs internet on the first run;
OpenML caches the files afterwards.

"offline": sklearn breast cancer + synthetic stand-ins, only for testing the
code without internet. Never report these as results.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

TABARENA_V01_TASKS = [
    363612, 363613, 363614, 363615, 363616, 363618, 363619, 363620,
    363621, 363623, 363624, 363625, 363626, 363627, 363628, 363629,
    363630, 363631, 363632, 363671, 363672, 363673, 363674, 363675,
    363676, 363677, 363678, 363679, 363681, 363682, 363683, 363684,
    363685, 363686, 363689, 363691, 363693, 363694, 363696, 363697,
    363698, 363699, 363700, 363702, 363704, 363705, 363706, 363707,
    363708, 363711, 363712,
]


def _encode_features(X: pd.DataFrame) -> np.ndarray:
    """Numeric columns kept, categorical columns ordinal-encoded, constant columns dropped."""
    num, cat = [], []
    for c in X.columns:
        vals = X[c].dropna()
        if vals.nunique() <= 1:
            continue
        (num if pd.to_numeric(vals, errors="coerce").notna().all() else cat).append(c)
    parts = []
    if num:
        parts.append(X[num].apply(pd.to_numeric, errors="coerce").to_numpy(float))
    if cat:
        parts.append(OrdinalEncoder().fit_transform(X[cat].astype(str)))
    return np.hstack(parts)


def _subsample(X, y, n, seed=0):
    if n and n < len(y):
        _, X, _, y = train_test_split(X, y, test_size=n, stratify=y, random_state=seed)
    return X, y


OPENML_CC18_SUITE = 99


def candidate_tasks():
    """(suite name, task id) for TabArena v0.1 first, then OpenML-CC18."""
    import openml
    tasks = [("TabArena", t) for t in TABARENA_V01_TASKS]
    try:
        tasks += [("CC18", t) for t in openml.study.get_suite(OPENML_CC18_SUITE).tasks]
    except Exception as e:
        print(f"[warn] could not load OpenML-CC18 suite: {e}")
    return tasks


def load_openml(max_features=10, n_rows=200, min_minority=12.5):
    import openml
    from openml.tasks import TaskType

    datasets, info = {}, []
    for suite, tid in candidate_tasks():
        try:
            task = openml.tasks.get_task(tid, download_splits=False)
            if task.task_type_id != TaskType.SUPERVISED_CLASSIFICATION:
                continue
            ds = task.get_dataset(download_data=False)
        except Exception as e:
            print(f"[warn] skipping task {tid}: {e}")
            continue
        q = ds.qualities
        # nanoTabPFN rule (OpenML counts the target as a feature) + minority >= 12.5 %
        if (q["NumberOfFeatures"] > max_features or q["NumberOfClasses"] != 2
                or q["PercentageOfInstancesWithMissingValues"] > 0
                or q["MinorityClassPercentage"] < min_minority
                or ds.name.lower() in {d.lower() for d in datasets}):
            continue
        X, y, _, _ = ds.get_data(target=task.target_name, dataset_format="dataframe")
        X, y = _subsample(X, y, n_rows)
        y = LabelEncoder().fit_transform(y)
        X = _encode_features(X.reset_index(drop=True))
        datasets[ds.name] = (X, y)
        info.append(dict(name=ds.name, suite=suite, openml_task=tid, openml_dataset=ds.dataset_id,
                         original_rows=int(q["NumberOfInstances"]), rows_used=len(y),
                         features=X.shape[1], minority_pct=round(100 * min(y.mean(), 1 - y.mean()), 1)))
    return datasets, pd.DataFrame(info)


def load_offline(n_rows=200):
    from sklearn.datasets import load_breast_cancer, make_classification

    datasets = {}
    X, y = load_breast_cancer(return_X_y=True)
    datasets["breast_cancer_5feat"] = _subsample(X[:, :5], y, n_rows)
    datasets["breast_cancer_30feat"] = _subsample(X, y, n_rows)
    for i, (f, sep) in enumerate([(4, 1.0), (8, 0.7), (10, 1.5)]):
        X, y = make_classification(n_samples=1000, n_features=f, n_informative=max(2, f // 2),
                                   n_redundant=0, class_sep=sep, random_state=i)
        datasets[f"synthetic_{i}"] = _subsample(X, y, n_rows)
    info = pd.DataFrame([dict(name=k, openml_task="-", openml_dataset="-", original_rows="-",
                              rows_used=len(v[1]), features=v[0].shape[1],
                              minority_pct=round(100 * min(v[1].mean(), 1 - v[1].mean()), 1))
                         for k, v in datasets.items()])
    return datasets, info


def load_datasets(source="openml", min_datasets=8, **kw):
    """At least `min_datasets` benchmarks: if <= 10 features gives fewer,
    the feature limit is relaxed to 15, then 20."""
    if source != "openml":
        return load_offline()
    for limit in (10, 15, 20):
        datasets, info = load_openml(max_features=limit, **kw)
        print(f"feature limit {limit}: {len(datasets)} datasets")
        if len(datasets) >= min_datasets:
            break
    info["feature_limit"] = limit
    return datasets, info

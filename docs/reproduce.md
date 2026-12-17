# Reproduce the frozen evaluation

Use a disposable, clean checkout because evaluation overwrites result tables. Install the root requirements. Obtain the original [VisA archive](https://registry.opendata.aws/visa/) separately and place the uncompressed tar container at `FULL-v4/data/external/VisA.tar`. Entries must match the relative paths in `FULL-v4/data/manifests/1cls.csv`. No training is required. Allow disk space for cached maps and time for feature extraction. A CUDA GPU is recommended.

Run from the repository root in order.

~~~sh
python FULL-v4.1/compute.py dev
python FULL-v4.1/compute.py audit
python FULL-v4.1/compute.py holdout
python FULL-v4.1/evaluate41.py
python FULL-v4.1/budgets.py
python FULL-v4.1/statistics41.py
python FULL-v4.1/tests/test_research.py
~~~

The existing frozen.json checks byte hashes of the original protocol, manifest and core sources. Git preserves their original line endings. develop.py documents selection and refuses to overwrite the freeze. The lightweight legacy.py adapter exposes the encoder without importing historical experiment folders. The research test checks archived prediction paths against the manifest. Notebook 05 reads the 39 calibration maps exported from the capsules seed-42 cache.

Compare the independent rows in image_macro.csv and mask_macro.csv with the archived commit. Hardware, Torch Hub revision and precision can affect results. This workflow regenerates primary metrics. Supplementary studies, the report and notebook outputs are archived snapshots. For repeat runs use a fresh checkout because completion markers enable resumption.

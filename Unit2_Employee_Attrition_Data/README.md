# Unit 2 – Enterprise Data Preparation for Employee Attrition

## Structure
```
data/raw/hr_attrition_raw.csv            input (synthetic, with injected quality problems)
data/generate_raw_data.py                regenerates the raw file
data/processed/hr_attrition_clean.csv    DELIVERABLE: clean dataset
data/processed/hr_attrition_model_ready.csv   encoded + scaled, train/test split column
data/processed/feature_dictionary.csv    treatment of every final feature
notebooks/Unit2_Enterprise_Data_Preparation_Attrition.ipynb   main notebook (already executed)
src/hr_preprocessing.py                  custom transformers + build_pipeline()
models/preprocessing_pipeline.joblib     fitted pipeline
reports/Data_Cleaning_Report.md          DELIVERABLE
reports/Feature_Engineering_Report.md    DELIVERABLE
reports/Pipeline_Documentation.md        DELIVERABLE
```

## Run
```
pip install -r requirements.txt
cd notebooks
jupyter notebook Unit2_Enterprise_Data_Preparation_Attrition.ipynb   # Run All
```
To use the real IBM HR Attrition CSV, save it as `data/raw/hr_attrition_raw.csv` (same column names) and re-run.
Run the notebook from the `notebooks/` folder (paths are relative).

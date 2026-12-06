# Breast FNAC cytology dataset metadata release

This directory contains public metadata files for the multi-center breast fine needle aspiration cytology (FNAC) dataset released through Zenodo. All direct patient identifiers have been removed before release. Patient and slide identifiers are anonymised study identifiers.

## Files included

* `master_metadata.csv`: Full metadata table with one row per whole-slide image (WSI). This file links patient identifiers, slide identifiers, stain type, study site, diagnostic group, Yokohama category, patch counts, scanner information, WSI file stems, and GeoJSON file stems.
* `patient_metadata.csv`: Patient-level metadata table with one row per anonymised patient identifier. This file includes demographic information, diagnosis group, Yokohama category, WSI counts, stain-specific WSI counts, and patch counts.
* `slide_metadata.csv`: Slide-level metadata table with one row per WSI.
* `site_metadata.csv`: Site-level summary table showing the number of patients, WSIs, diagnosis groups, Yokohama categories, stain types, and patch counts for each contributing study site.
* `class_summary.csv`: Class-level summary table for C1-C5 Yokohama reporting categories.
* `dataset_summary.csv`: Overall dataset-level summary statistics.
* `metadata_validation_summary.csv`: Summary of validation checks performed before release.
* `data_dictionary.csv`: Column definitions, allowed values, and expected formats for the released metadata files.

## Label schema

The dataset follows the International Academy of Cytology Yokohama System for breast FNAC reporting.

* C1: Insufficient or inadequate
* C2: Benign
* C3: Atypical
* C4: Suspicious for malignancy
* C5: Malignant

The extracted patch directory uses Roman numeral class folders. These map to the Yokohama categories as follows:

* `I` = C1 insufficient or inadequate
* `II` = C2 benign
* `III` = C3 atypical
* `IV` = C4 suspicious for malignancy
* `V` = C5 malignant

## Linking metadata to files

Each WSI is identified by `slide_number` and `wsi_file_stem`. The corresponding WSI file is stored as an NDPI file in one of the linked Zenodo WSI records listed in `../manifest/zenodo_files_manifest.csv`.

Each WSI-level GeoJSON annotation file is identified by `geojson_file_stem`. GeoJSON files are stored in the `geojson/` directory and contain rectangular patch-coordinate annotations for diagnostically relevant regions. Of the 470 WSIs, 446 contain one or more manually selected patch regions. Twenty-four WSIs are included in the WSI-level dataset and metadata but have no released extracted patches.

Extracted patches are stored in the `patches/` directory. The folder structure is:

`patches/<WSI identifier>/<class folder>/<patch image files>`

where the class folder is one of `I`, `II`, `III`, `IV`, or `V`.

## Notes for reuse

Patch labels are expert-verified reference labels for patch-wise cytomorphological classification. They should not be interpreted as final patient-level diagnoses. Final clinical diagnosis may require integration of cytology, clinical history, radiological findings, and histopathological correlation.

The dataset is diagnostically enriched because patches were manually selected from interpretable and diagnostically relevant regions. The released patch annotations are not exhaustive annotations of all cellular material on each WSI.

Patch images may vary in size because patch regions were manually selected to preserve diagnostically meaningful cytological context. Users may need to resize, crop, or pad patch images before using them in fixed-input-size machine learning pipelines.

The C1 category is under-represented relative to C2 and C5. Users should account for class imbalance during model training, validation, and interpretation.

## Recommended citation

Please cite the associated Zenodo dataset DOI and the accompanying manuscript when using this dataset.


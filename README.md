# Deep Learning-Based Feedforward-Cascade Control

This repository contains code and data used for the manuscript "Deep Learning-Based Feedforward-Cascade Control for Coagulant Dosing in a Drinking Water Treatment Plant".

The materials are organized by manuscript figure, supplementary figure, and table. Each folder contains the corresponding code, data, or result files needed for that part of the study.

## Folder Contents

- `data-preprocessing-and-modeling-data`: data preprocessing records and modeling datasets.
- `figure2-prediction-curves`: prediction-curve data and code.
- `figure3-shap-interpretation`: SHAP feature-interpretation data and code.
- `figure4-parallel-control-comparison`: parallel-control comparison data and code.
- `figure5-rainfall-event-attention`: rainfall-event attention data and code.
- `figures-s4-s6-woa-convergence`: WOA convergence code.
- `figure-s8-raw-water-condition-comparison`: raw-water condition comparison data and code.
- `figure-s9-lag-correlation`: lag-correlation data and code.
- `table1-field-performance`, `table-s1-non-probabilistic-correlation`, `table-s3-orthogonal-optimization-results`, `table-s5-model-comparison`: table data and calculation files.

## Environment

The code was organized for Python in the `Timesnet` conda environment. Main packages include `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `torch`, `xgboost`, and `shap`.

## Usage

Run scripts from their own folders so that local relative paths can find the accompanying data files.

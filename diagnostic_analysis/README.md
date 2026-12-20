# Diagnostic Analysis of Caps2OMe and Nmix

This directory contains prediction outputs for comparing Caps2OMe
and Nmix under original and shuffled sample ordering.

## File

`Diagnostic_Caps2OMe_Nmix_original_unrepaired.csv`

## Columns

| Column | Description |
| --- | --- |
| sequence | Input RNA sequence. |
| label | Binary reference label. |
| Caps2OMe_original_order_probability | Caps2OMe prediction probability using the original sample order. |
| Caps2OMe_shuffled_restored_probability | Caps2OMe prediction probability after shuffling samples and restoring predictions to the original sample order. |
| Nmix_original_order_probability | Nmix prediction probability using the original sample order. |
| Nmix_shuffled_restored_probability | Nmix prediction probability after shuffling samples and restoring predictions to the original sample order. |

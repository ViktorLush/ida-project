# Data

Keep original files unchanged in `raw/` and write Coke experiment tables to `outputs/tables/extensions/coke/`.

## Source

Primary source (instructor-provided Figshare collection):

- Collection: [Drug consumption, collected online in 2011–2012](https://figshare.le.ac.uk/collections/Drug_consumption_collected_online_in_2011-2012/4337687)
- DOI: [10.25392/leicester.data.c.4337687.v1](https://doi.org/10.25392/leicester.data.c.4337687.v1)
- Quantified file: `Quantified.csv` ([10.25392/leicester.data.7588409.v2](https://doi.org/10.25392/leicester.data.7588409.v2)), MD5 `6632c6231c769d583f94dc14e188d357`
- Documentation: `DBDescription.pdf` ([10.25392/leicester.data.7588412.v2](https://doi.org/10.25392/leicester.data.7588412.v2)), MD5 `7470e9ddc831f63b1ccd6a0c13217b50`
- Original (nominal) file: `Original.csv` ([10.25392/leicester.data.7588415.v1](https://doi.org/10.25392/leicester.data.7588415.v1)), MD5 `9662383f8de4744b80a904c9bf32806d`

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Citation:

Fehrman, Elaine; Egan, Vincent; Mirkes, Evgeny (2019). Drug consumption, collected online in 2011-2012. University of Leicester. Collection. https://doi.org/10.25392/leicester.data.c.4337687.v1

Alternative copies of the same study exist at the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/373/drug-consumption-quantified). This project uses the Figshare quantified file because it is the instructor-listed source and includes the original documentation PDF.

## Retrieval

From the project root:

```bash
python scripts/download_data.py
```

The script downloads the three Figshare files into `data/raw/`, leaves them unmodified, and checks MD5 checksums against the Figshare file records. Re-run with `--force` to replace local copies.

Raw CSVs and the PDF are not committed. Each teammate should run the download script locally.

## Expected contents after download

| File | Role |
| --- | --- |
| `raw/Quantified.csv` | Primary analysis table: 1,885 rows, 32 columns |
| `raw/Original.csv` | Same respondents with nominal demographic/personality codes |
| `raw/DBDescription.pdf` | Attribute meanings and category codes |
| `raw/retrieval.json` | Timestamped record written by the download script |

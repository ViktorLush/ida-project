# Stage 12 - Presentation assembly

Status: complete. `python scripts/build_presentation.py` generated the PDF deck
`presentation/ida_presentation.pdf`, editable source in that script, detailed
speaker notes and a slide manifest. Fifteen main slides total 15.0 minutes;
six backups support the five-minute Q&A. A suggested four-person allocation is
recorded in the notes and remains unconfirmed. No team member names or assigned
presentation date have been invented.

The deck covers all six grading items, including yearly labels, motivation,
every preprocessing choice, post-EDA target selection, the course-verified PCA
criteria, the frozen nested protocol and metric, single-attribute comparisons,
model/grid reasons, held-out results, subgroup errors, Semeron sensitivity,
recommendation and plausible research impact with survey limits. Backup slides
show all input distributions, complete single-attribute results and exact grids.
Notes contain source attribution and methodological details for questions.

The 21-page deck was rendered and every slide inspected. Native PDF text,
tables and evidence charts remain vector content; no required table is a
screenshot. Layout bounds reject text or table overflow during generation.
It is a PDF slide deck, with source scripts for editing, not a PowerPoint file.
Report and slides load the same generated numeric evidence through
src/reporting.py. Both reflect the confirmed lecture convention and dimensions
15, 2 and 25.

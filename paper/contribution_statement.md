## Contribution Statement (not counted)

We worked together and discussed the model choices, experiments, and findings as a group. Our approximate contribution split was 35% Samiul Haque, 30% Emmanuel Idoro, and 35% Erioluwa Olubadejo. The responsibilities below summarize each member's main area within that shared work.

**Samiul Haque (approximately 35%):** Data preparation and splitting in `src/data.py`, the TextCNN in `src/models.py`, and running all final experiments on the GPU, including the AdamW and momentum SGD comparison. Drafted the report and led its final revision, including the padding and near-duplicate audit (`src/audit.py`) and the report build (`paper/`).

**Emmanuel Idoro (approximately 30%):** The DistilBERT integration and fine-tuning workflow in `src/experiments.py` and the comparison of its saved results with the other models. Contributed to and reviewed the Background, Data, and Methods sections of the report (Sections II–IV).

**Erioluwa Olubadejo (approximately 35%):** The TF-IDF MLP baseline and the error analysis by category, length and rating in `src/report.py`. Contributed to and reviewed the Results, Discussion, and Conclusion sections of the report (Sections V–VII), including the recommendation to MapleMarket.

**AI tool use:** Claude Code (Anthropic) helped with the project code, README, the report draft and its final revision, and the post-hoc padding and near-duplicate audit (`src/audit.py`). ChatGPT helped review the repository and results, draft and edit the reflection wording, and revise the report, figures and contribution statement. The group is responsible for checking the code, results, and submitted text.

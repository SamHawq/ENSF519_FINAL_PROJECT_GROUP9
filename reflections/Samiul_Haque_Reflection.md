# ENSF 519 Individual Reflection

Samiul Haque | Group 9

## Why I chose this problem

Reviews are a useful part of online shopping, but generated reviews make them less reliable, and language models now make that cheap. I wanted to understand how a model learns to tell human-written text from generated text, and whether a small model trained from scratch could compete with a pretrained one. Building TextCNN from scratch connected the course material on neural networks and optimization to a practical problem.

## My contribution

I handled data preparation and splitting in src/data.py, implemented TextCNN in src/models.py, and ran all of the final experiments on my GTX 1660 SUPER, including the AdamW and momentum SGD comparison. I drafted the group report and led its final revision, including the padding and near-duplicate audit (src/audit.py, run with python main.py audit) and the scripts that build the report from the saved results.

## Challenges and what I learned

The most useful difficulty came late. While checking the results, I found that TextCNN max-pools over every position, including the padding added to make a batch rectangular, so a review's score could change depending on which reviews it was batched with. I wrote an audit that re-scored every review on its own with the saved checkpoints and re-tuned the threshold on validation data the same way. About 3% of predictions flipped, and TextCNN's F1 dropped by roughly half a point: 94.2 instead of 94.6 in-domain and 90.7 instead of 91.3 held-out. The conclusions held, so we reported the measured effect instead of retraining a day before the deadline. I learned that a model's output should not depend on how it is batched, and that a measured limitation is far more useful than a suspected one. Earlier, fp16 mixed precision produced NaN losses on my GPU, which taught me to check numerical stability before trusting a speed-up.

## Connection to my career

I want to work as a software engineer on products that use machine learning. This project gave me concrete habits for that work: record the seed, settings and hardware for every run so results can be traced; version trained checkpoints separately from code, because a mismatch between machines nearly cost us the right weights; and test that a model gives the same prediction for the same input however it is batched or served. I would also compare running cost before choosing a model, since DistilBERT was more accurate but about 100 times slower to run than TextCNN.

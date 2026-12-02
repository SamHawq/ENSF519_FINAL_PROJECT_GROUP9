# ENSF 519 Individual Reflection

Emmanuel Idoro | Group 9

## Why I chose this problem

I was interested in this project because online reviews affect what people buy, and generated reviews can make it harder to know what to trust. I wanted to see how the deep learning ideas from class could be applied to a problem people actually encounter. Comparing TextCNN with DistilBERT also gave us a practical question to investigate: whether better detection was worth the extra computing cost.

## My contribution

We worked on the project together and supported each other across the different parts. My contribution included the DistilBERT integration and fine-tuning workflow in src/experiments.py, comparing its results with TextCNN and the TF-IDF MLP, and helping prepare the background, data and methods sections of the report. I also helped review the final results and explain what the differences between the models meant.

## Challenges and what I learned

One challenge was understanding what made the model comparison fair. At first, it was easy to focus on whichever model had the highest F1 score. Working through the shared data splits, validation-based selection and three-seed results helped me see why one number was not enough. I learned to look at generalization, false positives and computing cost together. The held-out categories were especially useful because they showed how performance could change on unfamiliar reviews. I also learned that detecting GPT-2-generated text does not prove that a model can detect every kind of fake review.

## Connection to software engineering

As a future software engineer, I want to build systems that other people can understand, test and maintain. This project showed me why an ML feature needs a clear data pipeline, saved settings, usable model files and instructions that someone else can follow. I would apply these habits when adding an ML component to a software product. I would also check its failure cases and running cost before recommending it. For a review detector, that means helping moderators prioritize reviews while keeping a person responsible for the final decision.

# ENSF 519 Individual Reflection

Emmanuel Idoro | Group 9

## Why I chose this problem

I was interested in this project because online reviews affect what people buy, and generated reviews can make it harder to know what to trust. I wanted to see how the deep learning ideas from class could be applied to a problem people actually encounter. Comparing TextCNN with DistilBERT also gave us a practical question to investigate: whether better detection was worth the extra computing cost.

## My contribution

I worked on the DistilBERT integration and fine-tuning workflow in src/experiments.py and compared its saved results with the other models. I also contributed to and reviewed the Background, Data and Methods sections of the report. We discussed the findings together, but my main focus was explaining the pretrained model and its results. Samiul and Erioluwa covered the other main areas described in our contribution statement.

## Challenges and what I learned

One challenge was understanding what made the model comparison fair. It was easy to focus on whichever model had the highest F1 score. Working through the shared data splits, validation-based selection and three-seed results helped me see why one number was not enough. I learned to look at generalization, false positives and computing cost together. The held-out categories showed how performance could change on unfamiliar reviews. I also learned that detecting GPT-2-generated text does not prove that a model can detect every kind of fake review.

## Connection to software engineering

As a future software engineer, I want to build systems that other people can understand, test and maintain. This project showed me why an ML feature needs a clear data pipeline, saved settings, usable model files and instructions that someone else can follow. I would apply these habits when adding an ML component to a software product. I would also check its failure cases and running cost before recommending it. For a review detector, that means helping moderators prioritize reviews while keeping a person responsible for the final decision.

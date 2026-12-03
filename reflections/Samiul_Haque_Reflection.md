# ENSF 519 Individual Reflection

Samiul Haque | Group 9

## Why I chose this problem

I was interested in this problem because reviews are a useful part of online shopping, but generated reviews can make them less reliable. I wanted to understand how a model learns to distinguish human-written text from generated text. Building TextCNN from scratch made the project a useful way to connect the course material on neural networks and optimization with a practical application.

## My contribution

My main areas were data preparation and splitting in src/data.py, the TextCNN implementation in src/models.py, and running the experiments, including the AdamW and momentum SGD comparison. I helped organize the shared splits and record the settings and results so the models could be compared consistently. I discussed the findings with Emmanuel and Erioluwa, who focused on DistilBERT, the baseline and the report analysis.

## Challenges and what I learned

One challenge was deciding how to compare the optimizers fairly. A poor result at one learning rate does not necessarily mean an optimizer is unsuitable. I worked through this by comparing the four learning rates tested for each optimizer and looking at the training and validation curves. This helped me understand why learning rate, regularization and early stopping all matter. I also learned to distinguish lower training loss from better performance on unseen data. Recording the settings for each run made the comparison easier to explain and check.

## Connection to software engineering

In software engineering work, I would use these lessons when building features that depend on trained models. The data preparation and training steps need to be repeatable, with clear inputs, settings and outputs. I would keep these parts separate so another developer could diagnose a problem without changing the whole system. I would also compare runtime and resource needs before choosing a model for a product. A useful model needs to fit the system it will run in and be understandable to the people maintaining it.

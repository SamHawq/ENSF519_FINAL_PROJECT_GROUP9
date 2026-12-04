# ENSF 519 Individual Reflection

Emmanuel Idoro | Group 9

## Why I chose this problem

I chose this problem because online reviews affect what people buy, and generated reviews can make it harder to know what to trust. It gave us a practical way to use what we learned in class. I was interested in whether a pretrained model like DistilBERT would perform better than a model trained from scratch, and what the extra computing cost would be.

## My contribution

I worked on the DistilBERT integration and fine-tuning workflow in src/experiments.py. I compared its saved results with TextCNN and the TF-IDF MLP baseline. I also contributed to and reviewed the Background, Data and Methods sections of the report, particularly the explanation of the pretrained model and how we compared it with the others. We discussed the findings as a group, while each person focused on the areas listed in our contribution statement.

## Challenges and what I learned

One difficulty was explaining the model comparison beyond the F1 scores. DistilBERT performed better on unfamiliar categories, but it also took longer to run. I worked through this by comparing the saved scores and runtimes and checking how the results varied across the three seeds. This helped me understand why choosing a model depends on where it will be used. I also learned to be careful about what the results prove: detecting GPT-2-generated reviews does not mean a model can detect every kind of fake review.

## Connection to software engineering

I want to work as a software engineer. If I add an ML feature to a product, I would check how it handles new inputs, how long it takes to respond and what happens when it makes a mistake. I would also keep the model files, settings and instructions clear so another developer could run and check it. For this review detector, I would use the predictions to help moderators decide which reviews to check, while leaving the final decision to a person.

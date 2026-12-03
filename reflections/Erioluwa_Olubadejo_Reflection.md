# ENSF 519 Individual Reflection

Erioluwa Olubadejo | Group 9

## Why I chose this problem

I was interested in this project because a review detector could help moderators handle large amounts of text, but its mistakes could also affect real customers. I wanted to understand how we could judge whether a model was useful beyond its overall accuracy. Including a TF-IDF baseline gave us a clear starting point for deciding what the more complex models added.

## My contribution

I worked on the TF-IDF MLP baseline and the error analysis in src/report.py, and contributed to and reviewed the Results, Discussion and Conclusion sections of the report. I compared performance across product categories, review lengths and ratings, and helped explain the differences between the models. I also worked with the group on the recommendation to MapleMarket, using the results and limitations to describe a realistic role for the detector.

## Challenges and what I learned

One challenge was explaining why the baseline performed well on familiar categories but dropped more on held-out categories. I worked through the category-level results and the precision and recall values instead of relying only on overall F1. This showed that the baseline missed more generated reviews in unfamiliar categories even when its precision remained high. Looking at short reviews and confident mistakes also helped me connect the numerical results to examples. I learned that error analysis is useful for finding limitations that an average score can hide.

## Connection to software engineering

In software engineering work, I would apply this approach when evaluating a feature before release. I would check which inputs cause failures, explain the limits clearly and use that evidence to guide improvements. For an ML feature, I would also consider the consequences of false positives and false negatives for users. This project made the need for human review clear: a prediction about how a review was written should help a moderator make a decision, and should not automatically decide whether a customer's review is honest.
